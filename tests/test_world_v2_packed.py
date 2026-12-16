"""Check isolation of two cells through both trial screening and response."""
from pathlib import Path
import sys
from types import SimpleNamespace

from ase import Atoms
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pxd_epc import (AnalyticalPhysicalBasisDecoder, PxDEPCConfig, PxDSCFModel,
                     VariationalSCFConfig, build_crystal_graph)
from world_v2_packed import cell_factors, packed_forward


def test_independent_cells_and_sternheimer_gradients():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = PxDSCFModel(config=PxDEPCConfig(enable_dos_head=False),
                            scf_config=VariationalSCFConfig(max_scf_iters=100, max_pcg_iters=160),
                            physical_basis=AnalyticalPhysicalBasisDecoder())
        model.train()
        hartree = model.bridge.flow_refiner.hartree
        samples = []
        for formula, length in (("AlO", 3.5), ("TiNFe", 4.9)):
            atoms = Atoms(formula, scaled_positions=[[0., 0., 0.], [.45, .5, .5], [.5, .2, .1]][:2 if length < 4 else 3],
                          cell=[length]*3, pbc=True)
            g = build_crystal_graph(atoms)
            _, _, _, vec = g.deformed_geometry()
            feats = tuple(torch.randn(len(g.z), 128, width) for width in (25, 25, 25, 24, 24, 24))
            samples.append(SimpleNamespace(name=formula, z=g.z, pos=g.pos, cell=g.cell, features=feats,
                                           vec=vec, edge=g.edge_index, factors=cell_factors(hartree, g.pos, g.cell)))
        c, t, _, rms, *_ = packed_forward(model, samples)
        assert float(rms.max()) <= 1e-7
        ref = []
        for s, trial in zip(samples, t.split([2, 3])):
            h, info = model.bridge(*s.features, s.z, s.pos, s.cell, s.edge, s.vec, physical_basis=model.decoder)
            scr = info["screening"]
            f = model.scf_layer.functional(h, info["s_1"], s.z, s.edge, s.vec, s.pos, s.cell, scr, hartree)
            torch.testing.assert_close(trial, scr["coeff"], atol=1e-6, rtol=1e-5)
            ref.append(scr["coeff"] + model.scf_layer(f)["delta_coeff_scf"])
        ref = torch.cat(ref)
        torch.testing.assert_close(c, ref, atol=5e-6, rtol=1e-4)
        weights = (model.scf_layer.drive_site[0].weight, model.bridge.bridge.context[0].weight,
                   hartree.ktf_mlp[-1].weight, model.scf_layer.bond.weight)
        probe = torch.randn_like(ref)
        actual = torch.autograd.grad((c * probe).sum(), weights)
        expected = torch.autograd.grad((ref * probe).sum(), weights)
        for grad, target in zip(actual, expected):
            assert torch.linalg.norm(grad - target) < 0.005 * torch.linalg.norm(target) + 1e-7
    finally:
        torch.set_num_threads(threads)
