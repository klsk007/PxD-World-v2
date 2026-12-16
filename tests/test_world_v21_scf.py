"""Regression tests for shell-sized SCF state and Cartesian response."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxd_epc import AnalyticalPhysicalBasisDecoder, PxDEPCConfig, PxDSCFModel, VariationalSCFConfig
from test_pxd_epc_physics import activate_epc_couplings, make_compressed_h3s_hydride
from test_variational_scf_physics import _graph


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def _model(*, bond=False):
    torch.manual_seed(18)
    model = PxDSCFModel(
        config=PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6),
        physical_basis=AnalyticalPhysicalBasisDecoder(n_shells=8, cutoff=4.5, orthogonal=True),
        scf_config=VariationalSCFConfig(
            hidden_dim=64, drive_init_scale=0.03, max_scf_iters=100, scf_tol=1e-13,
            enable_bond_dipole=bond,
        ),
    ).double().eval()
    activate_epc_couplings(model)
    return model


def test_eight_shell_moments_hessian_and_field():
    model = _model()
    graph = _graph(make_compressed_h3s_hydride())
    field = graph.pos.new_tensor([0.003, -0.004, 0.002], requires_grad=True)
    out = model.forward_graph(graph, external_field=field, compute_forces=False, return_functional=True)
    f, x = out["scf_functional"], out["delta_coeff_scf"]
    assert f.hardness.shape == (len(graph.z), 7, 8, 8)
    assert x.shape == (len(graph.z), 8, 49)
    assert out["scf_converged"] and out["scf_residual_rms"] <= 1e-13
    assert not list(model.decoder.parameters())
    for key in ("coeff_trial", "coeff", "delta_coeff_scf"):
        q, p = model.decoder.exact_multipole_moments(out[key], graph.z)
        assert q.sum().abs() < 1e-14
        torch.testing.assert_close(f.moments(out[key]), (q, p), atol=0, rtol=0)
    q, p = model.decoder.exact_multipole_moments(out["coeff"], graph.z)
    torch.testing.assert_close((out["charges"], out["dipoles_cart"]), (q, p), atol=0, rtol=0)
    torch.testing.assert_close(out["macroscopic_dipole"], p.sum(0), atol=1e-13, rtol=0)
    grad, = torch.autograd.grad(out["energy"], field)
    torch.testing.assert_close(grad, -p.sum(0), atol=1e-12, rtol=0)

    point = torch.randn_like(x, requires_grad=True)
    direction = torch.randn_like(x)
    grad, = torch.autograd.grad(f.energy(point), point, create_graph=True)
    hvp, = torch.autograd.grad(grad, point, direction)
    torch.testing.assert_close(hvp, f.hvp(point, direction), atol=1e-12, rtol=0)
    assert (hvp * direction).sum() >= model.scf_layer.config.eta_min * direction.square().sum()


@pytest.mark.parametrize("bond", [False, True])
def test_eight_shell_checkpoint_and_trial(tmp_path, bond):
    model = _model(bond=bond)
    graph = _graph(make_compressed_h3s_hydride())
    field = graph.pos.new_tensor([0.01, -0.02, 0.03])
    out = model.forward_graph(graph, external_field=field)
    path = tmp_path / "eight.pt"
    model.save_checkpoint(path)
    restored = PxDSCFModel.from_checkpoint(path).eval()
    assert restored.scf_layer.physical_basis is restored.decoder
    assert restored.config.orthogonal_basis and restored.config.n_shells == 8
    assert restored.decoder.cutoff == 4.5 and restored.config.cutoff == 2.5
    actual = restored.forward_graph(graph, external_field=field)
    for key in ("energy", "forces", "dos_ef", "coeff", "macroscopic_dipole"):
        torch.testing.assert_close(actual[key], out[key], atol=1e-13, rtol=0)
    frozen = restored.forward_graph(graph, external_field=field, scf_max_iters=0, compute_forces=False)
    assert frozen["scf_iters"] == 0
    torch.testing.assert_close(frozen["coeff"], actual["coeff_trial"], atol=0, rtol=0)


@pytest.mark.parametrize("decoder", ["native", "analytical_paw"])
def test_legacy_configuration_roundtrip(tmp_path, decoder):
    conf = PxDEPCConfig(width=12, flow_steps=1, flow_channels=6, cutoff=2.5, decoder_type=decoder)
    basis = AnalyticalPhysicalBasisDecoder(cutoff=3.7) if decoder == "analytical_paw" else None
    model = PxDSCFModel(config=conf, physical_basis=basis).double().eval()
    graph = _graph(make_compressed_h3s_hydride())
    path = tmp_path / "three.pt"
    model.save_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    for key in ("n_shells", "basis_cutoff", "orthogonal_basis"):
        del payload["config"][key]
    torch.save(payload, path)
    restored = PxDSCFModel.from_checkpoint(path).eval()
    assert restored.config.n_shells == 3 and not restored.config.orthogonal_basis
    if basis is not None:
        assert restored.config.basis_cutoff == restored.decoder.cutoff == 3.7
    expected = model.forward_graph(graph, compute_forces=False)
    actual = restored.forward_graph(graph, compute_forces=False)
    for key in ("coeff", "charges", "dipoles_cart", "dos_ef", "energy"):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-14, rtol=0)


def test_rebind_removes_inactive_projection():
    model = _model()
    assert model.bridge.flow_refiner.multipole_head is not None
    model.bind_physical_basis(AnalyticalPhysicalBasisDecoder(n_shells=8))
    assert model.bridge.flow_refiner.multipole_head is None
    assert not model.config.orthogonal_basis
    assert model.scf_layer.physical_basis is model.decoder
    assert not any("multipole_head." in key for key in model.state_dict())
