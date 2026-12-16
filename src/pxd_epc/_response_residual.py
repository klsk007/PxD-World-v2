"""Local harmonic correction and matched NIMS finite-displacement data."""

from __future__ import annotations

import lzma
import math
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from torch import nn

from .graph import DifferentiableCrystalGraph


class HarmonicResidual(nn.Module):
    """Signed local correction in eV at fixed, unwrapped equilibrium coordinates.

    Each directed bond contributes the square of its linearized stretch and
    angular change. The angular coordinate is n_ij . sum_k f_ik n_ik with unit
    directions n and weights f fixed at the reference. Its variation at fixed
    weights annihilates infinitesimal rigid rotations as well as translations.
    This is a residual, so no positivity constraint is imposed on its springs.
    """

    def __init__(self, cutoff: float = 4.0, width: int = 32):
        super().__init__()
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        self.cutoff = float(cutoff)
        self.embedding = nn.Embedding(100, width)
        self.spring = nn.Sequential(
            nn.Linear(2 * width + 2, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )
        nn.init.zeros_(self.spring[-1].weight)
        nn.init.zeros_(self.spring[-1].bias)

    def forward(self, reference: DifferentiableCrystalGraph, displacement: torch.Tensor):
        if displacement.shape != reference.pos.shape:
            raise ValueError("displacement must match the reference cell's atom order")
        i, j = reference.edge_index
        vec = reference.deformed_geometry()[2]
        r = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        if (r <= 0).any():
            raise ValueError("zero-length edge at harmonic reference")
        direction = vec / r
        x = r / self.cutoff
        taper = (1 - x.square()).clamp_min(0).pow(3)
        du = displacement[j] - displacement[i]
        stretch = (direction * du).sum(-1, keepdim=True)
        dn = (du - direction * stretch) / r

        def neighbor_sum(value):
            return value.new_zeros(reference.pos.shape).index_add(0, i, taper * value)[i]

        moment = neighbor_sum(direction)
        angle = (moment * direction).sum(-1, keepdim=True)
        dangle = (dn * moment + direction * neighbor_sum(dn)).sum(-1, keepdim=True)
        h = self.embedding(reference.z)
        stiffness = self.spring(torch.cat([h[i], h[j], x, angle], dim=-1))
        variation = torch.cat([stretch, r * dangle], dim=-1)
        # Directed list counts both orientations.
        return 0.25 * (taper * stiffness * variation.square()).sum()


def _cell(section):
    points = section["points"]
    return Atoms(
        symbols=[p["symbol"] for p in points],
        scaled_positions=[p["coordinates"] for p in points],
        masses=[p["mass"] for p in points],
        cell=section["lattice"],
        pbc=True,
    )


def _check_cell(expected, actual):
    """Reject even a same-species permutation before using a force array."""
    if list(expected.symbols) != list(actual.symbols) or not np.allclose(
        expected.cell.array, actual.cell, rtol=0, atol=1e-9
    ):
        raise ValueError("phonon cell, species or primitive basis mismatch")
    diff = (expected.positions - actual.positions) @ np.linalg.inv(actual.cell)
    if np.max(np.abs(diff - np.rint(diff))) > 1e-8:
        raise ValueError("phonon atom order or origin mismatch")


class NimsHarmonic:
    """Symmetry-expanded *total periodic* IFCs from the large harmonic cell.

    Use the phono3py file's dedicated single displacements and its own symmetry
    tolerance. No NAC is enabled in Phonopy. No synthetic equilibrium forces
    enter the fit. Signed pairs remove the even force component where available.
    For one-sided data the site symmetry average cancels symmetry-invariant
    offsets when the displacement has no invariant component. Remaining
    finite-step/anharmonic error requires an independent convergence study.
    """

    def __init__(self, path: str | Path, *, small_cell: bool = False):
        import yaml
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms

        with lzma.open(path, "rt", encoding="utf8") as handle:
            text = handle.read()
        data = yaml.load(
            text if small_cell else text.split("\ndisplacement_pairs:", 1)[0],
            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
        )
        # The optional second mesh is for finite-size checks only. Retain
        # strictly the first displacement in each pair family, never paired_with.
        prefix = "" if small_cell else "phonon_"
        unit = _cell(data["unit_cell"])
        self.phonon = Phonopy(
            PhonopyAtoms(
                symbols=unit.get_chemical_symbols(),
                positions=unit.positions,
                cell=unit.cell.array,
                masses=unit.get_masses(),
            ),
            supercell_matrix=data[prefix + "supercell_matrix"],
            primitive_matrix=data.get("primitive_matrix", np.eye(3)),
            symprec=float(data["phono3py"]["symmetry_tolerance"]),
        )
        self.atoms = _cell(data[prefix + "supercell"])
        self.primitive = _cell(data["primitive_cell"])
        prim = self.phonon.primitive
        _check_cell(self.atoms, self.phonon.supercell)
        _check_cell(self.primitive, prim)
        _check_cell(_cell(data["phonon_primitive_cell"]), prim)
        self.s2p = torch.tensor([prim.p2p_map[s] for s in prim.s2p_map], dtype=torch.long)
        self.masses = torch.tensor(self.primitive.get_masses())
        self.cell = torch.tensor(self.primitive.cell.array)
        self.born = torch.tensor(data["nac"]["born_effective_charge"], dtype=torch.float64)
        self.eps_inf = torch.tensor(data["nac"]["dielectric_constant"], dtype=torch.float64)
        records = data["displacement_pairs" if small_cell else "phonon_displacements"]
        self.u = torch.zeros((len(records), len(self.atoms), 3), dtype=torch.float64)
        self.forces = torch.tensor([d["forces"] for d in records], dtype=torch.float64)
        for row, d in enumerate(records):
            if not 1 <= d["atom"] <= len(self.atoms):
                raise ValueError("invalid displacement site")
            self.u[row, d["atom"] - 1] = torch.tensor(d["displacement"], dtype=torch.float64)
        if self.forces.shape != self.u.shape or not torch.isfinite(self.forces).all():
            raise ValueError("incomplete phonon forces")
        self.phonon.dataset = {
            "natom": len(self.atoms),
            "first_atoms": [
                {"number": d["atom"] - 1, "displacement": np.array(d["displacement"])}
                for d in records
            ],
        }

    def raw_ifc(self, forces: torch.Tensor | None = None):
        """Return unprojected 3N by 3N supercell Phi after removing net drift."""
        forces = self.forces if forces is None else forces.detach().cpu().double()
        if forces.shape != self.u.shape or not torch.isfinite(forces).all():
            raise ValueError("invalid single-displacement forces")
        corrected = forces - forces.mean(1, keepdim=True)
        self.phonon.forces = corrected.numpy()
        self.phonon.produce_force_constants(
            calculate_full_force_constants=True,
            fc_calculator="traditional", show_drift=False,
        )
        fc = torch.tensor(self.phonon.force_constants)
        return fc.permute(0, 2, 1, 3).reshape(3 * len(self.atoms), -1)

    def gamma(self, phi):
        """Contract a full supercell IFC with the normalized uniform repeat."""
        n = len(self.atoms)
        selector = nn.functional.one_hot(self.s2p, len(self.primitive)).to(phi)
        selector = selector / math.sqrt(n / len(self.primitive))
        basis = torch.kron(selector, torch.eye(3, dtype=phi.dtype, device=phi.device))
        return basis.T @ phi @ basis
