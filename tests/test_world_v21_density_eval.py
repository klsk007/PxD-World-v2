"""Grid and file-format parity for the DFT-1616 benchmark runner."""

import hashlib
from pathlib import Path
import sys

from ase import Atoms
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_pxd_world_v21_dft1616 import export_chgcar, reconstruct_both
from pxd_epc.physical_basis import AnalyticalPhysicalBasisDecoder
from pxd_epc.vasp_io import read_chgcar


def test_periodic_both_modes_and_fixed_width_export(tmp_path):
    atoms = Atoms(
        "SiTiAu",
        scaled_positions=[[0.01, 0.93, 0.02], [-0.56, 0.5, 0.31], [0.86, 0.17, 1.8]],
        cell=[[2.1, 0.2, -0.4], [0.0, 3.5, 0.2], [0.1, -0.1, 2.3]], pbc=True,
    )
    basis = AnalyticalPhysicalBasisDecoder(n_shells=8, cutoff=4.5, orthogonal=True)
    rng = torch.Generator().manual_seed(16)
    coeffs = [torch.randn(3, 8, 49, dtype=torch.float64, generator=rng) for _ in range(2)]
    shape = (8, 9, 11)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        fields, probe_error = reconstruct_both(basis, atoms, shape, coeffs, chunk=4096)
        assert probe_error < 1e-12
        for field, c in zip(fields, coeffs):
            native = basis.reconstruct_grid(atoms, c, shape)
            np.testing.assert_allclose(native.numpy(), field, rtol=1e-12, atol=1e-12)
    finally:
        torch.set_num_threads(previous)

    path = tmp_path / "CHGCAR"
    digest = export_chgcar(path, "test", "converged", atoms, fields[0] * atoms.get_volume())
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    lines = path.read_bytes().splitlines()[10 + len(atoms):]
    assert all(len(line) == 90 for line in lines[:-1])
    assert len(lines[-1]) == 18 * (np.prod(shape) % 5)
    assert path.read_bytes().endswith(b"\n")
    parsed, rho = read_chgcar(path)
    np.testing.assert_array_equal(parsed.numbers, atoms.numbers)
    np.testing.assert_allclose(rho, fields[0], rtol=1e-7, atol=1e-7)
