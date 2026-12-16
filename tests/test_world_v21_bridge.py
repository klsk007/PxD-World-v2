"""Equivariance and cell isolation for the K-shell bridge readout."""
from pathlib import Path
import sys
from types import SimpleNamespace

from ase import Atoms
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pxd_epc import AnalyticalPhysicalBasisDecoder, PxDEPCConfig, PxDSCFModel, VariationalSCFConfig, build_crystal_graph
from pxd_epc.flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL
from world_v2_packed import cell_factors, packed_forward
from e3nn import o3


@pytest.fixture
def model():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(64)
            yield PxDSCFModel(
                config=PxDEPCConfig(enable_dos_head=False, flow_steps=1, flow_solver="euler",
                                    flow_channels=32),
                scf_config=VariationalSCFConfig(eta_min=3., drive_init_scale=.01, hidden_dim=96,
                                                 max_scf_iters=100, max_pcg_iters=160),
                physical_basis=AnalyticalPhysicalBasisDecoder(8, 4.5, orthogonal=True)
            )
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("parity", [1, -1])
def test_trial_rotation_and_inversion(model, parity):
    flow, basis = model.double().bridge.flow_refiner, model.decoder
    h = torch.randn(4, 842, dtype=torch.double)
    z = torch.tensor([8, 14, 26, 74])
    coeff = flow.trial_coefficients(h, flow.std_scalar(h, z), z, basis)
    assert coeff.shape == (4, 8, 49)
    assert basis.exact_multipole_moments(coeff, z)[0].sum().abs() < 1e-14
    rotation = parity * o3.rand_matrix(dtype=h.dtype)
    transformed = h.clone()
    expected = []
    for ell in range(7):
        n, _, sign, sl = GROUPS[NATURAL_GROUP_FOR_ELL[ell]]
        d = o3.Irrep(ell, sign).D_from_matrix(rotation)
        transformed[:, sl] = (h[:, sl].reshape(len(z), n, -1) @ d.T).flatten(1)
        expected.append(coeff[:, :, ell**2:(ell+1)**2] @ d.T)
    actual = flow.trial_coefficients(transformed, flow.std_scalar(transformed, z), z, basis)
    torch.testing.assert_close(actual, torch.cat(expected, dim=-1), atol=1e-12, rtol=1e-12)


def test_packed_trial_gradients_and_cell_neutrality(model):
    flow = model.bridge.flow_refiner
    samples = []
    for formula, size in (("TiO", 3.7), ("SiW", 4.4)):
        atoms = Atoms(formula, scaled_positions=[[.01, .03, .02], [.55, .46, .5]],
                      cell=[size]*3, pbc=True)
        g = build_crystal_graph(atoms)
        feats = tuple(torch.randn(2, 128, w) for w in (25, 25, 25, 24, 24, 24))
        samples.append(SimpleNamespace(z=g.z, pos=g.pos, cell=g.cell, features=feats,
                                       edge=g.edge_index, vec=g.deformed_geometry()[-1],
                                       factors=cell_factors(flow.hartree, g.pos, g.cell)))
    relaxed, trial, _, residual, *_ = packed_forward(model, samples)
    assert residual.max() <= 1e-7
    independent = []
    for s, x, t in zip(samples, relaxed.chunk(2), trial.chunk(2)):
        for coeff in (x, t):
            q, _ = model.decoder.exact_multipole_moments(coeff, s.z)
            assert q.sum().abs() < 1e-6
        h, info = model.bridge(*s.features, s.z, s.pos, s.cell, s.edge, s.vec,
                               physical_basis=model.decoder)
        scr = info["screening"]
        torch.testing.assert_close(t, scr["coeff"], atol=1e-6, rtol=1e-5)
        f = model.scf_layer.functional(h, info["s_1"], s.z, s.edge, s.vec, s.pos, s.cell,
                                      scr, flow.hartree)
        independent.append(scr["coeff"] + model.scf_layer(f)["delta_coeff_scf"])
    target = torch.cat(independent)
    torch.testing.assert_close(relaxed, target, atol=2e-6, rtol=1e-5)
    probe = torch.randn_like(target)
    weights = (flow.multipole_head.monopole.weight, flow.multipole_head.outputs[-1].weight,
               model.scf_layer.drive_site[0].weight)
    packed = torch.autograd.grad((relaxed * probe).sum(), weights)
    native = torch.autograd.grad((target * probe).sum(), weights)
    for a, b in zip(packed, native):
        assert b.norm() > 0
        assert (a-b).norm() < .005 * b.norm() + 1e-7