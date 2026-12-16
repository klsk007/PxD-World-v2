"""O(3)-Equivariant Wannier Hamiltonian Head & GPU-capable `PxD-EPW` Tc / Conductivity Engine.

Extends closed-loop `PxD-EPC` into a full machine-learning `EPW` framework:
  1. `EquivariantWannierHead`: Predicts real-space atom-projected Wannier Hamiltonians
     `H(R_cell)` in Wannier90's exact Lowdin spherical-harmonic gauge (`num_iter = 0`),
     with strict O(3) rotation + spatial inversion + atom-permutation equivariance,
     exact Hermiticity `H(+R_cell) == H(-R_cell)^T`, and query-subset invariance.
  2. Differentiable Bloch Fourier solver `bloch_bands_and_velocities`: Enables hybrid
     supervision combining sparse `wannier90_hr.dat` gauge-anchoring with dense `EIGENVAL`
     band-spectrum backpropagation (`torch.linalg.eigh`), and analytical group velocities
     `v_{nk} = (1/hbar) <u_{nk} | dH(k)/dk_cart | u_{nk}>`.
  3. `compute_epw_tc_and_conductivity`: Folded-Gamma calculation of phonon frequencies
     `omega_{q,nu}` (from `PxD-EPC` forces), Wannier electron-phonon matrix elements
     `g_{mn,nu}(k, q)` (from `dH/du`), Eliashberg `alpha^2 F(omega)`, strong-coupling
     Allen-Dynes `T_c`, and temperature-dependent EPC electrical conductivity `sigma(T)`
     (S/m) / resistivity `rho(T)` (uOhm*cm) via an isotropic Allen-Ziman relaxation time.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.geometry import minkowski_reduce
from ase.data import atomic_numbers, chemical_symbols
import numpy as np
import torch
from torch import nn

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3

from .flow_epc import GROUPS

# Physical constants (CODATA 2018)
KB_EV_PER_K = 8.617333262145e-5          # eV / K
HBAR_EV_S = 6.582119569e-16              # eV * s
E_CHARGE_C = 1.602176634e-19             # C
AMU_TO_EV_S2_A2 = 1.036426965e-28        # 1 amu in eV * s^2 / A^2
ZERO_POINT_PREFAC_A2_EV_AMU = HBAR_EV_S**2 / (2 * AMU_TO_EV_S2_A2)

# Map (L, parity) -> index inside PxD-EPC 842-d GROUPS
GROUP_BY_LP: dict[tuple[int, int], int] = {
    (ell, p): idx
    for idx, (_, ell, p, _) in enumerate(GROUPS)
    if not (ell == 0 and p == -1)
}


def _w90_real_harmonics_cartesian(cart_unit: torch.Tensor, ell: int) -> torch.Tensor:
    """Evaluate Wannier90 Table 3.1 Cartesian real spherical harmonics (component-normalized).

    Ordering in Wannier90:
      ell = 0 (s) : [1]
      ell = 1 (p) : [pz, px, py]
      ell = 2 (d) : [dz2, dxz, dyz, dx2-y2, dxy]
      ell = 3 (f) : [fz3, fxz2, fyz2, fz(x2-y2), fxyz, fx(x2-3y2), fy(3x2-y2)]
    """
    x, y, z = cart_unit[:, 0], cart_unit[:, 1], cart_unit[:, 2]
    if ell == 0:
        return torch.ones((cart_unit.shape[0], 1), dtype=cart_unit.dtype, device=cart_unit.device)
    if ell == 1:
        s3 = math.sqrt(3.0)
        return torch.stack([s3 * z, s3 * x, s3 * y], dim=-1)
    if ell == 2:
        s5_2 = 0.5 * math.sqrt(5.0)
        s15 = math.sqrt(15.0)
        s15_2 = 0.5 * math.sqrt(15.0)
        return torch.stack(
            [
                s5_2 * (2.0 * z * z - x * x - y * y),
                s15 * x * z,
                s15 * y * z,
                s15_2 * (x * x - y * y),
                s15 * x * y,
            ],
            dim=-1,
        )
    if ell == 3:
        c1 = 0.5 * math.sqrt(7.0)
        c2 = math.sqrt(21.0 / 8.0)
        c4 = 0.5 * math.sqrt(105.0)
        c5 = math.sqrt(105.0)
        c6 = math.sqrt(35.0 / 8.0)
        x2, y2, z2 = x * x, y * y, z * z
        return torch.stack(
            [
                c1 * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2),
                c2 * x * (4.0 * z2 - x2 - y2),
                c2 * y * (4.0 * z2 - x2 - y2),
                c4 * z * (x2 - y2),
                c5 * x * y * z,
                c6 * x * (x2 - 3.0 * y2),
                c6 * y * (3.0 * x2 - y2),
            ],
            dim=-1,
        )
    raise ValueError(f"Unsupported Wannier shell ell={ell} (expected 0, 1, 2, or 3)")


def compute_e3nn_to_w90_orthogonal_matrices(max_ell: int = 3) -> dict[int, torch.Tensor]:
    """Compute exact orthogonal matrices T_ell mapping e3nn cyclic-(y,z,x) irreps -> Wannier90 basis."""
    idx = torch.arange(128, dtype=torch.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0)) * idx
    z = 1.0 - 2.0 * (idx + 0.5) / 128.0
    r_xy = torch.sqrt((1.0 - z * z).clamp(min=0.0))
    cart = torch.stack([r_xy * torch.cos(phi), r_xy * torch.sin(phi), z], dim=-1)
    cyc = cart[:, [1, 2, 0]]

    mats: dict[int, torch.Tensor] = {}
    for ell in range(max_ell + 1):
        y_e3nn = o3.spherical_harmonics(
            ell, cyc, normalize=True, normalization="component"
        )  # (P, 2l+1)
        y_w90 = _w90_real_harmonics_cartesian(cart, ell)  # (P, 2l+1)
        # Solve y_e3nn @ M = y_w90  =>  y_w90 = y_e3nn @ T^T  =>  T = M^T
        sol = torch.linalg.lstsq(y_e3nn, y_w90).solution
        t_mat = sol.transpose(0, 1).contiguous()
        ident_err = float(
            (t_mat @ t_mat.transpose(0, 1) - torch.eye(2 * ell + 1, dtype=torch.float64)).abs().max()
        )
        assert ident_err < 1e-12, f"Non-orthogonal W90 basis map for ell={ell}: err={ident_err}"
        mats[ell] = t_mat
    return mats


@dataclass
class AtomShellSlice:
    atom_idx: int
    z_num: int
    ell: int
    orb_start: int
    orb_end: int


# Default active Wannier-subspace valence electron counts (after standard closed-shell semi-core exclusion).
# Used ONLY when a legacy checkpoint did not explicitly serialize `valence_electrons_by_symbol` in `WannierBasisSpec`
# and the caller did not pass `nelect_wannier` / `--nelect` / `--valence`.
DEFAULT_WANNIER_VALENCE_BY_SYMBOL: dict[str, float] = {
    "H": 1.0,
    "Be": 2.0,
    "Mg": 2.0,
    "B": 3.0,
    "Al": 3.0,
    "C": 4.0,
    "Si": 4.0,
    "N": 5.0,
    "P": 5.0,
    "O": 6.0,
    "S": 6.0,
    "Se": 6.0,
    "Te": 6.0,
}

# The legacy Hyd81 checkpoint lacks explicit counts. Its Ca 3s/3p and
# La 5s bands were excluded, whereas La 5p was retained. These numbers
# cannot be inferred from the chemical symbols in arbitrary new bases.
_HYD81_SHELLS = {"H": (0,), "S": (0, 1, 2), "Ca": (0, 1, 2), "La": (0, 1, 2, 3)}
_HYD81_VALENCE = {"Ca": 2.0, "La": 9.0}


# Stage 4/5 of scripts/fetch_public_epc_databases.py explicitly choose these
# active shells and occupations. Do not infer them for unannotated bases.
UNIFIED_WANNIER_SPECS: dict[str, tuple[tuple[int, ...], float]] = {
    "H": ((0,), 1.0),
    "Li": ((0, 1), 1.0),
    "Na": ((0, 1), 1.0),
    "K": ((0, 1), 1.0),
    "Rb": ((0, 1), 1.0),
    "Cs": ((0, 1), 1.0),
    "Be": ((0, 1), 2.0),
    "Mg": ((0, 1, 2), 2.0),
    "Ca": ((0, 1, 2), 2.0),
    "Sr": ((0, 1, 2), 2.0),
    "Ba": ((0, 1, 2), 2.0),
    "Sc": ((0, 1, 2), 3.0),
    "Y": ((0, 1, 2), 3.0),
    "La": ((0, 1, 2, 3), 9.0),
    "Ti": ((0, 1, 2), 4.0),
    "Zr": ((0, 1, 2), 4.0),
    "Hf": ((0, 1, 2), 4.0),
    "V": ((0, 1, 2), 5.0),
    "Nb": ((0, 1, 2), 5.0),
    "Ta": ((0, 1, 2), 5.0),
    "Cr": ((0, 1, 2), 6.0),
    "Mo": ((0, 1, 2), 6.0),
    "W": ((0, 1, 2), 6.0),
    "Ru": ((0, 1, 2), 8.0),
    "Os": ((0, 1, 2), 8.0),
    "Rh": ((0, 1, 2), 9.0),
    "Ir": ((0, 1, 2), 9.0),
    "Ni": ((0, 1, 2), 10.0),
    "Pd": ((0, 1, 2), 10.0),
    "Pt": ((0, 1, 2), 10.0),
    "Cu": ((0, 1, 2), 11.0),
    "Ag": ((0, 1, 2), 11.0),
    "Au": ((0, 1, 2), 11.0),
    "Zn": ((0, 1, 2), 12.0),
    "Cd": ((0, 1, 2), 12.0),
    "B": ((0, 1), 3.0),
    "Al": ((0, 1, 2), 3.0),
    "Ga": ((0, 1, 2), 3.0),
    "In": ((0, 1, 2), 3.0),
    "C": ((0, 1), 4.0),
    "Si": ((0, 1, 2), 4.0),
    "Ge": ((0, 1, 2), 4.0),
    "Sn": ((0, 1, 2), 4.0),
    "Pb": ((0, 1, 2), 4.0),
    "N": ((0, 1), 5.0),
    "P": ((0, 1, 2), 5.0),
    "As": ((0, 1, 2), 5.0),
    "Sb": ((0, 1, 2), 5.0),
    "Bi": ((0, 1, 2), 5.0),
    "O": ((0, 1), 6.0),
    "S": ((0, 1, 2), 6.0),
    "Se": ((0, 1, 2), 6.0),
    "Te": ((0, 1, 2), 6.0),
    "F": ((0, 1), 7.0),
    "Cl": ((0, 1, 2), 7.0),
    "Br": ((0, 1, 2), 7.0),
    "I": ((0, 1, 2), 7.0),
}


class MissingWannierValenceError(ValueError):
    """The subspace occupation requires explicit semi-core information."""


def _integer_r_vectors(r_vectors: np.ndarray | torch.Tensor) -> np.ndarray:
    raw = r_vectors.detach().cpu().numpy() if isinstance(r_vectors, torch.Tensor) else np.asarray(r_vectors)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"`r_vectors` must have shape (Nr, 3), got {raw.shape}")
    if (raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()
            or np.any(raw >= 2**63) or np.any(raw <= -(2**63))
            or (raw.dtype.kind == "f" and np.any(raw != np.trunc(raw)))):
        raise ValueError("r_vectors must contain finite integer lattice indices.")
    return raw.astype(np.int64, copy=False)


def _atomic_number_list(z: torch.Tensor | np.ndarray) -> list[int]:
    raw = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
    if (raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in "iu"
            or np.any(raw < 1) or np.any(raw >= len(chemical_symbols))):
        raise ValueError("Expected a nonempty vector of valid integer atomic numbers.")
    return raw.tolist()


def parse_valence_spec(spec: str | dict[str, float]) -> dict[str, float]:
    """Parse per-element active Wannier valence counts, e.g. `'Ca=2,H=1'` or `{'Ca': 2.0, 'H': 1.0}`."""
    if isinstance(spec, dict):
        items = list(spec.items())
    elif isinstance(spec, str):
        items = []
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            sep = "=" if "=" in tok else (":" if ":" in tok else None)
            if sep is None:
                raise ValueError(
                    f"Invalid valence token {tok!r} in {spec!r}; expected 'Symbol=count' (e.g. 'Ca=2,H=1')."
                )
            sym_s, val_s = tok.split(sep, 1)
            items.append((sym_s.strip(), float(val_s.strip())))
    else:
        raise TypeError(f"Unsupported valence spec type: {type(spec)!r}")

    if not items:
        raise ValueError("Valence electron specification cannot be empty.")
    out: dict[str, float] = {}
    for sym, val in items:
        if sym not in atomic_numbers or sym == "X":
            raise ValueError(f"Unknown chemical symbol {sym!r} in valence specification.")
        if sym in out or isinstance(val, (bool, np.bool_)):
            raise ValueError(f"Duplicate or invalid valence for {sym!r}.")
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"Valence electron count for {sym!r} must be finite and > 0, got {val!r}.")
        out[str(sym)] = fval
    return out


class WannierBasisSpec:
    """Defines per-element spherical-harmonic shells and active Wannier electron counts."""

    def __init__(
        self,
        shells_by_symbol: dict[str, tuple[int, ...]],
        valence_electrons_by_symbol: dict[str, float] | None = None,
        fermi_aligned: bool = False,
    ):
        if not isinstance(shells_by_symbol, dict) or not shells_by_symbol:
            raise ValueError("WannierBasisSpec requires nonempty shells_by_symbol.")
        if not isinstance(fermi_aligned, bool):
            raise ValueError("fermi_aligned must be a boolean.")
        self.shells_by_symbol: dict[str, tuple[int, ...]] = {}
        for sym, shells in shells_by_symbol.items():
            if sym not in atomic_numbers or sym == "X":
                raise ValueError(f"Unknown chemical symbol {sym!r} in WannierBasisSpec.")
            # The readout has one slot per (atom, ell), so repeated radial
            # shells would overwrite each other and create spurious zero bands.
            if (not isinstance(shells, (list, tuple)) or not shells
                    or any(not isinstance(ell, Integral) or isinstance(ell, bool)
                           or not 0 <= ell <= 3 for ell in shells)
                    or len(set(shells)) != len(shells)):
                raise ValueError(f"Expected unique integer shells in 0..3 for {sym}, got {shells!r}.")
            self.shells_by_symbol[sym] = tuple(map(int, shells))
        self.shells_by_z = {
            atomic_numbers[sym]: shells for sym, shells in self.shells_by_symbol.items()
        }
        self.valence_electrons_by_symbol: dict[str, float] | None = (
            parse_valence_spec(valence_electrons_by_symbol)
            if valence_electrons_by_symbol is not None
            else None
        )
        self.valence_by_z: dict[int, float] = (
            {atomic_numbers[sym]: val for sym, val in self.valence_electrons_by_symbol.items()}
            if self.valence_electrons_by_symbol is not None
            else {}
        )
        if self.valence_by_z.keys() - self.shells_by_z.keys():
            raise ValueError("Valence metadata names an element absent from the Wannier basis.")
        self.fermi_aligned = fermi_aligned

    def to_dict(self) -> dict[str, Any]:
        shells_dict = {k: list(v) for k, v in self.shells_by_symbol.items()}
        if self.valence_electrons_by_symbol is None and not self.fermi_aligned:
            return shells_dict
        payload: dict[str, Any] = {"shells": shells_dict, "fermi_aligned": self.fermi_aligned}
        if self.valence_electrons_by_symbol is not None:
            payload["valence_electrons"] = dict(self.valence_electrons_by_symbol)
        return payload

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WannierBasisSpec":
        if isinstance(d, dict) and "shells" in d:
            return cls(
                d["shells"],
                valence_electrons_by_symbol=d.get("valence_electrons"),
                fermi_aligned=d.get("fermi_aligned", False),
            )
        return cls(d)

    @classmethod
    def unified_multidomain(
        cls, *, fermi_aligned: bool = True, symbols: Iterable[str] | None = None
    ) -> "WannierBasisSpec":
        """Construct the public dataset basis, optionally restricted to the given elements."""
        if isinstance(symbols, str):
            symbols = (symbols,)
        selected = set(UNIFIED_WANNIER_SPECS if symbols is None else symbols)
        unsupported = selected - UNIFIED_WANNIER_SPECS.keys()
        if unsupported:
            raise KeyError(f"Unsupported elements in unified Wannier basis: {sorted(unsupported)}")
        specs = {s: pair for s, pair in UNIFIED_WANNIER_SPECS.items() if s in selected}
        return cls(
            {s: shells for s, (shells, _) in specs.items()},
            valence_electrons_by_symbol={s: valence for s, (_, valence) in specs.items()},
            fermi_aligned=fermi_aligned,
        )

    @classmethod
    def from_json(
        cls, path: str | Path, *, fermi_aligned: bool | None = None
    ) -> "WannierBasisSpec":
        """Load a Stage 4 basis or legacy shells dictionary, ignoring extra Stage 4 metadata."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected a Wannier basis JSON object in {path}")
        if fermi_aligned is not None:
            if "shells" not in data:
                data = {"shells": data}
            data["fermi_aligned"] = fermi_aligned
        return cls.from_dict(data)

    def layout_for_z(self, z: torch.Tensor | np.ndarray) -> tuple[list[AtomShellSlice], int]:
        """Model orbitals always follow input atom order, even for interleaved species."""
        z_list = _atomic_number_list(z)
        slices: list[AtomShellSlice] = []
        offset = 0
        for a_idx, z_val in enumerate(z_list):
            if z_val not in self.shells_by_z:
                raise KeyError(
                    f"Element Z={z_val} ({chemical_symbols[z_val]}) missing from WannierBasisSpec {self.shells_by_symbol}"
                )
            for ell in self.shells_by_z[z_val]:
                dim = 2 * ell + 1
                slices.append(AtomShellSlice(a_idx, z_val, ell, offset, offset + dim))
                offset += dim
        return slices, offset

    @classmethod
    def from_projections(cls, projections: list[str]) -> "WannierBasisSpec":
        """Read one full-shell Wannier90 projection line per species (e.g. S: s;p;d)."""
        species = {}
        for line in projections:
            sym, sep, rest = line.partition(":")
            sym = sym.strip()
            names = [s.strip().lower() for s in rest.split(";")]
            if not sep or sym in species or any(s not in ("s", "p", "d", "f") for s in names):
                raise ValueError(f"Unsupported or duplicate Wannier90 projection {line!r}.")
            # Wannier90 param_get_projections iterates sites, then l and mr
            # in increasing order within a species line, even for 'p;s'.
            species[sym] = tuple(sorted("spdf".index(s) for s in names))
        return cls(species)

    def orbital_indices_from_projections(
        self, atoms: Atoms, projections: list[str] | None = None
    ) -> np.ndarray:
        """Return the source HR indices for each orbital in model/POSCAR order."""
        symbols = atoms.get_chemical_symbols()
        if projections is None:
            groups = [s for i, s in enumerate(symbols) if not i or s != symbols[i - 1]]
            if len(groups) != len(set(groups)):
                raise ValueError("Interleaved POSCAR species require explicit Wannier90 projections.")
            projections = [
                sym + ": " + ";".join("spdf"[ell] for ell in self.shells_by_symbol[sym])
                for sym in groups
            ]
        source = self.from_projections(projections)
        if set(source.shells_by_symbol) != set(symbols):
            raise ValueError("Wannier90 projection species do not match POSCAR.")
        source_starts = {}
        start = 0
        for sym, shells in source.shells_by_symbol.items():
            if set(shells) != set(self.shells_by_symbol.get(sym, ())):
                raise ValueError(f"Wannier90 projection shells for {sym} do not match the basis.")
            for site, species in enumerate(symbols):
                if species == sym:
                    for ell in shells:
                        source_starts[site, ell] = start
                        start += 2 * ell + 1
        indices = []
        for sl in self.layout_for_z(atoms.numbers)[0]:
            start = source_starts[sl.atom_idx, sl.ell]
            indices.extend(range(start, start + 2 * sl.ell + 1))
        return np.asarray(indices, dtype=np.int64)

    def wannier_electrons_for_z(
        self,
        z: torch.Tensor | np.ndarray,
        valence_override: dict[str, float] | str | None = None,
    ) -> tuple[float, str]:
        """Compute total active Wannier-subspace electron count for atomic numbers `z`."""
        z_list = _atomic_number_list(z)
        if not set(z_list).issubset(self.shells_by_z):
            raise ValueError("Cannot infer occupation for atoms absent from the Wannier basis.")
        override_by_z: dict[int, float] = {}
        if valence_override is not None:
            parsed = parse_valence_spec(valence_override)
            override_by_z = {atomic_numbers[sym]: val for sym, val in parsed.items()}
            if not set(z_list).intersection(override_by_z):
                raise ValueError("The valence override names no element in this structure.")

        total_e = 0.0
        used_override = False
        used_default = False
        for z_val in z_list:
            sym = chemical_symbols[z_val]
            if z_val in override_by_z:
                total_e += override_by_z[z_val]
                used_override = True
            elif z_val in self.valence_by_z:
                total_e += self.valence_by_z[z_val]
            elif sym in DEFAULT_WANNIER_VALENCE_BY_SYMBOL:
                total_e += DEFAULT_WANNIER_VALENCE_BY_SYMBOL[sym]
                used_default = True
            elif (not self.valence_by_z and self.shells_by_symbol == _HYD81_SHELLS
                  and sym in _HYD81_VALENCE):
                total_e += _HYD81_VALENCE[sym]
                used_default = True
            else:
                raise MissingWannierValenceError(
                    f"Cannot automatically infer active Wannier electron count for element '{sym}' (Z={z_val}), "
                    "because semi-core band exclusion depends on POTCAR and `exclude_bands`. "
                    "Specify `valence_electrons_by_symbol` in `WannierBasisSpec`, or pass `nelect_wannier` / "
                    "`--nelect` / `--valence` (or explicit `--fermi`)."
                )
        source = (
            "valence_override"
            if used_override
            else ("default_valence_table" if used_default else "basis_spec_valence")
        )
        return float(total_e), source


def enumerate_lattice_r_vectors(
    cell: np.ndarray | torch.Tensor,
    cutoff: float = 5.8,
    pos: np.ndarray | torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate a symmetric set of integer translations, always including R=0.

    With positions, include all cells containing neighbors within the cutoff.
    Without positions, use conservative component bounds for wrapped atoms.
    """
    c = np.asarray(cell.detach().cpu() if isinstance(cell, torch.Tensor) else cell, dtype=np.float64)
    if c.shape != (3, 3) or not np.isfinite(c).all() or np.linalg.matrix_rank(c) != 3:
        raise ValueError("cell must be a finite nonsingular (3, 3) matrix.")
    if not math.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError("cutoff must be finite and positive.")

    def integer_box(bounds: np.ndarray) -> np.ndarray:
        ext = np.floor(bounds + 1e-9).astype(np.int64)
        axes = [np.arange(-v, v + 1) for v in ext]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    reduced, transform = minkowski_reduce(c)
    inv = np.linalg.inv(reduced)
    if pos is None:
        # |R_i| <= r_c |C^-1[:,i]| + |s_ji,i|, with |s_ji,i| <= 1.
        # For nearly parallel axes a box in the reduced basis can be much
        # smaller. The unknown fractional offsets transform as s @ T^-1.
        bounds = 1.0 + cutoff * np.linalg.norm(np.linalg.inv(c), axis=0)
        reduced_bounds = (np.abs(np.rint(np.linalg.inv(transform))).sum(axis=0)
                          + cutoff * np.linalg.norm(inv, axis=0))
        if np.prod(reduced_bounds) < np.prod(bounds):
            shifts = integer_box(reduced_bounds) @ transform
            shifts = shifts[np.all(np.abs(shifts) <= bounds + 1e-9, axis=1)]
            shifts = shifts[np.lexsort(shifts.T[::-1])]
        else:
            shifts = integer_box(bounds)
        return shifts, np.ones(len(shifts))

    p = np.asarray(pos.detach().cpu() if isinstance(pos, torch.Tensor) else pos, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("pos must be a nonempty finite (N, 3) array.")
    # Enumerate about each pair's nearest *fractional* image in a reduced
    # basis. This leaves a residual of <= 1/2 along each reciprocal vector
    # even for unwrapped atoms. The unimodular transform recovers the input
    # basis without a huge mostly-empty Cartesian product for skew cells.
    candidates = integer_box(0.5 + cutoff * np.linalg.norm(inv, axis=0))
    cart = candidates @ reduced
    i, j = np.triu_indices(len(p))
    displacements = p[j] - p[i]
    step = max(1, 262144 // len(candidates))
    active = []
    for begin in range(0, len(i), step):
        disp = displacements[begin : begin + step]
        center = -np.rint(disp @ inv).astype(np.int64)
        delta = (disp + center @ reduced)[:, None, :] + cart
        pair, vec = np.where(np.einsum("ijk,ijk->ij", delta, delta) <= (cutoff + 1e-9)**2)
        active.append((center[pair] + candidates[vec]) @ transform)
    shifts = np.concatenate(active)
    shifts = np.unique(np.concatenate((shifts, -shifts)), axis=0)
    return shifts, np.ones(len(shifts))


def _validated_hr(r_vectors, deg, h_r) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = _integer_r_vectors(r_vectors)
    d, h = np.asarray(deg), np.asarray(h_r)
    if not len(r) or len(np.unique(r, axis=0)) != len(r):
        raise ValueError("HR files require a nonempty set of distinct r_vectors.")
    if (d.shape != (len(r),) or d.dtype.kind not in "iuf" or not np.isfinite(d).all()
            or np.any(d < 1) or np.any(np.trunc(d) != d)):
        raise ValueError("deg must contain a positive integer for every lattice vector.")
    if (h.ndim != 3 or h.shape[0] != len(r) or h.shape[1] == 0 or h.shape[1] != h.shape[2]
            or h.dtype.kind not in "iufc" or not np.isfinite(h).all()):
        raise ValueError("h_r must be a finite (Nr, Nw, Nw) array.")
    return r, d.astype(np.float64), h.astype(np.complex128 if np.iscomplexobj(h) else np.float64, copy=False)


def read_wannier90_hr(hr_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a Wannier90 HR file, preserving nonzero imaginary parts as complex128."""
    lines = Path(hr_path).read_text(encoding="ascii").splitlines()
    if len(lines) < 5:
        raise ValueError(f"Truncated HR file {hr_path}")
    num_wann, nrpts = int(lines[1]), int(lines[2])
    if num_wann <= 0 or nrpts <= 0:
        raise ValueError(f"Invalid HR dimensions in {hr_path}")
    deg: list[int] = []
    idx = 3
    while len(deg) < nrpts and idx < len(lines):
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    if len(deg) != nrpts or idx == len(lines):
        raise ValueError(f"Corrupt HR degeneracies in {hr_path}")
    raw = np.loadtxt(lines[idx:], dtype=np.float64, ndmin=2)
    n2 = num_wann * num_wann
    if raw.shape != (nrpts * n2, 7) or not np.isfinite(raw).all():
        raise ValueError(f"Corrupt HR data in {hr_path}")
    blocks = raw.reshape(nrpts, n2, 7)
    if not np.all(blocks[:, :, :3] == blocks[:, :1, :3]):
        raise ValueError(f"Inconsistent lattice vector in HR block in {hr_path}")
    indices = blocks[:, :, 3:5]
    if np.any((indices < 1) | (indices > num_wann) | (indices != np.trunc(indices))):
        raise ValueError(f"Invalid HR orbital indices in {hr_path}")
    m, n = np.moveaxis(indices.astype(np.int64) - 1, -1, 0)
    if not np.all(np.sort(m * num_wann + n, axis=1) == np.arange(n2)):
        raise ValueError(f"Duplicate HR orbital indices in {hr_path}")
    values = blocks[:, :, 5]
    if np.any(blocks[:, :, 6]):
        values = values + 1j * blocks[:, :, 6]
    h_r = np.empty((nrpts, num_wann, num_wann), dtype=values.dtype)
    h_r[np.arange(nrpts)[:, None], m, n] = values
    return _validated_hr(blocks[:, 0, :3], deg, h_r)


def write_wannier90_hr(
    hr_path: str | Path,
    r_vectors: np.ndarray,
    deg: np.ndarray,
    h_r: np.ndarray,
    comment: str = "PxD-EPW predicted O(3)-equivariant Wannier Hamiltonian",
):
    """Export real-space Hamiltonian (Nr, Nw, Nw) to standard Wannier90 `wannier90_hr.dat` format."""
    r_vectors, deg, h_r = _validated_hr(r_vectors, deg, h_r)
    if "\n" in comment or "\r" in comment or not comment.isascii():
        raise ValueError("HR comment must be a single ASCII line.")
    p = Path(hr_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    nrpts, nw, _ = h_r.shape
    with p.open("w", encoding="ascii", newline="\n") as f:
        f.write(f" {comment}\n")
        f.write(f"{nw:12d}\n")
        f.write(f"{nrpts:12d}\n")
        deg_ints = [int(round(x)) for x in deg]
        for start in range(0, nrpts, 15):
            f.write(" ".join(f"{d:4d}" for d in deg_ints[start : start + 15]) + "\n")
        for r_i in range(nrpts):
            rx, ry, rz = int(r_vectors[r_i, 0]), int(r_vectors[r_i, 1]), int(r_vectors[r_i, 2])
            for n_col in range(nw):
                for m_row in range(nw):
                    val = float(np.real(h_r[r_i, m_row, n_col]))
                    im = float(np.imag(h_r[r_i, m_row, n_col])) if np.iscomplexobj(h_r) else 0.0
                    f.write(f"{rx:5d} {ry:4d} {rz:4d} {m_row + 1:4d} {n_col + 1:4d} "
                            f"{val:22.15e} {im:22.15e}\n")


def canonicalize_vasp_hr_to_poscar(
    atoms: Atoms,
    basis_spec: WannierBasisSpec,
    r_vectors: np.ndarray,
    deg: np.ndarray,
    h_r: np.ndarray,
    *,
    projections: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unwrap VASP `mlwf.F` `[-0.5, 0.5)` trial-center folding back to continuous POSCAR positions.

    VASP 6.x wraps each atom's fractional coordinate `s_i` into `s_vasp in [-0.5, 0.5)` (`s_vasp = s_i - L_i`,
    `L_i in Z^3`) when building `wannier90.amn` projections. When an atom near `s = 0.5` rattles across the
    half-cell boundary (`0.499 -> 0.501`), `L_i` jumps by `1`, shifting `H_{mn}(R)` by `L_i - L_j`.
    Mapping `H_canon(R + L_i - L_j)[m, n] = H_vasp(R)[m, n] / deg(R)` restores continuous POSCAR atom centers
    while preserving every Bloch eigenvalue `varepsilon_{nk}` identically (`U(k) H(k) U(k)^dagger`).

    Pass the actual species lines from `begin projections` (one full-shell
    line per species). Omitting them assumes contiguous POSCAR blocks in
    POSCAR species order. Permute both HR axes before applying center shifts.
    """
    r_in, degeneracies, h = _validated_hr(r_vectors, deg, h_r)
    layout, nw = basis_spec.layout_for_z(atoms.numbers)
    if h.shape[1] != nw:
        raise ValueError(f"HR num_wann={h.shape[1]} disagrees with basis size {nw}.")
    order = basis_spec.orbital_indices_from_projections(atoms, projections)
    if not np.array_equal(order, np.arange(nw)):
        h = h[:, order][:, :, order]
    if (not np.isfinite(atoms.cell.array).all() or np.linalg.matrix_rank(atoms.cell.array) != 3
            or not np.isfinite(atoms.positions).all()):
        raise ValueError("Canonicalization requires finite positions and a nonsingular cell.")
    s_frac = atoms.get_scaled_positions(wrap=False)
    s_mod1 = np.mod(s_frac, 1.0)
    # Allow only roundoff at the half-cell tie: a genuine 0.5 - 5e-10
    # position must not be translated by an entire lattice vector.
    s_vasp = np.where(s_mod1 >= 0.5 - 8*np.finfo(float).eps, s_mod1 - 1.0, s_mod1)
    l_atom = np.rint(s_frac - s_vasp).astype(np.int64)  # (N_atoms, 3)

    atom_of_orb = np.zeros(nw, dtype=np.int64)
    for sl in layout:
        atom_of_orb[sl.orb_start : sl.orb_end] = sl.atom_idx
    l_orb = l_atom[atom_of_orb]  # (Nw, 3)

    # Distinct center differences are usually few. Index by actual integer
    # vectors so even far-unwrapped atoms do not allocate a giant dense box.
    dl = l_orb[:, None, :] - l_orb[None, :, :]
    shifts, inverse = np.unique(dl.reshape(-1, 3), axis=0, return_inverse=True)
    shifted = (r_in[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    all_r = np.concatenate((shifted, -shifted, np.zeros((1, 3), dtype=np.int64)))
    r_ext, indices = np.unique(all_r, axis=0, return_inverse=True)
    indices = indices.reshape(-1)[:len(shifted)].reshape(len(shifts), len(r_in))
    h_canon = np.zeros((len(r_ext), nw, nw), dtype=h.dtype)
    for i, idx in enumerate(indices):
        m, n = np.where(inverse.reshape(nw, nw) == i)
        h_canon[idx[:, None], m, n] = h[:, m, n] / degeneracies[:, None]
    return r_ext, np.ones(len(r_ext)), h_canon


@dataclass(frozen=True)
class WannierRPlan:
    """Precomputed device-resident lattice-shift plan avoiding repeated CPU Minkowski reductions."""

    r_tensor: torch.Tensor
    r_map: dict[tuple[int, int, int], int]
    neg_t: torch.Tensor
    req_t: torch.Tensor | None


class EquivariantWannierHead(nn.Module):
    """Strictly O(3)-equivariant real-space Wannier Hamiltonian head on top of PxD-EPC `h_1`."""

    def __init__(
        self,
        basis_spec: WannierBasisSpec,
        tb_cutoff: float = 5.8,
        n_rbf: int = 12,
        edge_hidden: int = 96,
        *,
        local_context_only: bool = False,
    ):
        super().__init__()
        if not isinstance(basis_spec, WannierBasisSpec) or max(basis_spec.shells_by_z) >= 100:
            raise ValueError("EquivariantWannierHead requires a WannierBasisSpec with 1 <= Z <= 99.")
        if not isinstance(local_context_only, bool):
            raise ValueError("local_context_only must be a boolean.")
        if not math.isfinite(tb_cutoff) or tb_cutoff <= 0:
            raise ValueError("tb_cutoff must be finite and positive.")
        if any(not isinstance(v, Integral) or isinstance(v, bool) or v < 1 for v in (n_rbf, edge_hidden)):
            raise ValueError("n_rbf and edge_hidden must be positive integers.")
        self.basis_spec = basis_spec
        self.tb_cutoff = float(tb_cutoff)
        self.n_rbf = n_rbf
        self.local_context_only = local_context_only
        self._r_prep_cache: OrderedDict[
            tuple[float, bytes, tuple[int, ...], bytes, bytes],
            tuple[np.ndarray, dict[tuple[int, int, int], int], list[int], list[int] | None],
        ] = OrderedDict()
        self.max_ell = max(
            (ell for shells in basis_spec.shells_by_symbol.values() for ell in shells),
            default=2,
        )
        if self.max_ell > 3:
            raise ValueError(f"Unsupported max_ell={self.max_ell} > 3")

        # Preserve the serialized radial grid convention for all old
        # checkpoints. Exactly 0.75 used to give zero width at construction.
        r_min = 0.75 if self.tb_cutoff != 0.75 else self.tb_cutoff / 2
        self.register_buffer(
            "rbf_centers",
            torch.linspace(r_min, self.tb_cutoff, n_rbf, dtype=torch.float64),
        )
        rbf_width = (self.tb_cutoff - r_min) / max(n_rbf - 1, 1)
        self.rbf_gamma = 1.0 / (rbf_width * rbf_width)
        t_mats = compute_e3nn_to_w90_orthogonal_matrices(max_ell=self.max_ell)
        for ell, t_mat in t_mats.items():
            self.register_buffer(f"t_w90_{ell}", t_mat.to(torch.float64))

        # Precompute Wigner-3j CG coupling tensors sqrt(2L+1) * (l1 l2 L; m1 m2 M) for l1, l2 in 0..max_ell
        self.cg_channels: list[tuple[int, int, int, int]] = []  # (l1, l2, L, parity)
        for l1 in range(self.max_ell + 1):
            for l2 in range(self.max_ell + 1):
                req_p = (-1) ** (l1 + l2)
                for cap_l in range(abs(l1 - l2), l1 + l2 + 1):
                    w3j = o3.wigner_3j(l1, l2, cap_l, dtype=torch.float64) * math.sqrt(2 * cap_l + 1)
                    self.register_buffer(f"w3j_{l1}_{l2}_{cap_l}", w3j)
                    self.cg_channels.append((l1, l2, cap_l, req_p))

        # Species & shell embeddings
        self.z_embed = nn.Embedding(100, 16)
        self.onsite_level = nn.Embedding(100, self.max_ell + 1)  # baseline atomic level for s, p, d[, f]
        nn.init.zeros_(self.onsite_level.weight)

        # Species-aware local coordination encoder (distinguishes H in H3S vs CaH6 vs LaH10!)
        self.coord_env_mlp = nn.Sequential(
            nn.Linear(n_rbf + 16, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )
        # On-site node readout with species-aware coordination, intensive composition mean_z, & volume
        onsite_in_dim = 64 + 16 + 16 + 32 + 2
        self.onsite_scalar_mlp = nn.Sequential(
            nn.Linear(onsite_in_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.onsite_diag_mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, self.max_ell + 1),
        )
        nn.init.zeros_(self.onsite_diag_mlp[-1].weight)
        nn.init.zeros_(self.onsite_diag_mlp[-1].bias)

        # Normalized O(3)-equivariant species-aware geometric crystal-field multipoles (scaled by 0.05!)
        # Used for on-site crystal-field splittings (e.g. cubic L=4 eg-t2g) and L=2 bond-axis anisotropy
        self.n_geom_ch = 8
        self.max_cap_l = max(2 * self.max_ell, 4)
        self.geom_cf_rad = nn.Linear(n_rbf + 16, self.n_geom_ch, bias=False)

        def _onsite_ch(cap_l: int, req_p: int) -> int:
            base_c = GROUPS[GROUP_BY_LP[(cap_l, req_p)]][0]
            if 1 <= cap_l <= self.max_cap_l and req_p == ((-1) ** cap_l):
                return base_c + self.n_geom_ch
            return base_c

        self.onsite_proj = nn.ModuleDict()
        for l1, l2, cap_l, req_p in self.cg_channels:
            if (cap_l, req_p) not in GROUP_BY_LP:
                continue
            key = f"{l1}_{l2}_{cap_l}"
            self.onsite_proj[key] = nn.Linear(_onsite_ch(cap_l, req_p), 1, bias=False)

        # Off-site hopping network: uses clean PxD-EPC h_1 irreps (smooth dH/du deformation potentials!)
        self.nat_hop_keys: list[tuple[int, int, int]] = []
        self.env_hop_proj = nn.ModuleDict()
        for l1, l2, cap_l, req_p in self.cg_channels:
            if ((-1) ** cap_l) == req_p:
                self.nat_hop_keys.append((l1, l2, cap_l))
            if (cap_l, req_p) in GROUP_BY_LP:
                base_c = GROUPS[GROUP_BY_LP[(cap_l, req_p)]][0]
                self.env_hop_proj[f"{l1}_{l2}_{cap_l}"] = nn.Linear(2 * base_c, 1, bias=False)

        # Directional O(3)-invariant scalar contractions <h_I,L, Y_L(r_IJ)> and <h_I,L, h_J,L> (L=1..4)
        # Includes normalized geometric L=2,4 crystal-field axes so colinear bridges (e.g. H-S-H) separate cleanly!
        self.dir_inv_ells = [ell for ell in (1, 2, 3, 4) if (ell, (-1) ** ell) in GROUP_BY_LP]
        self.dir_proj = nn.ModuleDict()
        for ell in self.dir_inv_ells:
            ch_e = _onsite_ch(ell, (-1) ** ell)
            self.dir_proj[str(ell)] = nn.Linear(3 * ch_e, 12, bias=False)
        dir_feat_dim = 12 * len(self.dir_inv_ells)

        # Pair context MLP -> Slater-Koster radial amplitudes + environment gates
        edge_in_dim = (n_rbf + 2) + dir_feat_dim + 64 + 64 + 16 + 16
        n_sk = len(self.nat_hop_keys)
        n_env = len(self.env_hop_proj)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, n_sk + n_env),
        )

    def _transform_to_w90(
        self, block_e3nn: torch.Tensor, l1: int, l2: int
    ) -> torch.Tensor:
        """Rotate (..., 2*l1+1, 2*l2+1) block from e3nn cyclic basis to Wannier90 Cartesian basis."""
        t1 = getattr(self, f"t_w90_{l1}").to(dtype=block_e3nn.dtype)
        t2 = getattr(self, f"t_w90_{l2}").to(dtype=block_e3nn.dtype)
        return torch.einsum("ab,...bc,dc->...ad", t1, block_e3nn, t2)

    def _prepare_eval_r_vectors(
        self,
        r_req: np.ndarray,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
    ) -> tuple[np.ndarray, dict[tuple[int, int, int], int], list[int], list[int] | None]:
        """Use one deterministic order for neighborhood sums across all queries (LRU-cached for static geometries)."""
        can_cache = (not pos_def.requires_grad) and (not cell_def.requires_grad)
        cache_key = None
        if can_cache:
            c_np = np.asarray(cell_def.detach().cpu(), dtype=np.float64)
            p_np = np.asarray(pos_def.detach().cpu(), dtype=np.float64)
            if c_np.shape == (3, 3) and p_np.ndim == 2 and p_np.shape[1] == 3 and len(p_np) > 0:
                if np.isfinite(c_np).all() and np.isfinite(p_np).all():
                    cache_key = (
                        self.tb_cutoff,
                        np.ascontiguousarray(r_req).tobytes(),
                        r_req.shape,
                        np.ascontiguousarray(c_np).tobytes(),
                        np.ascontiguousarray(p_np).tobytes(),
                    )
                    hit = self._r_prep_cache.get(cache_key)
                    if hit is not None:
                        self._r_prep_cache.move_to_end(cache_key)
                        return hit

        active, _ = enumerate_lattice_r_vectors(cell_def, self.tb_cutoff, pos_def)
        # The active set includes both signs. Extra (possibly inactive)
        # translations must also have a partner for Hermitian averaging.
        r_eval = np.unique(np.concatenate((active, r_req, -r_req)), axis=0)
        r_map = {tuple(row): i for i, row in enumerate(r_eval.tolist())}
        neg_indices = [r_map[tuple(row)] for row in (-r_eval).tolist()]
        req_indices = None if np.array_equal(r_req, r_eval) else [
            r_map[tuple(row)] for row in r_req.tolist()
        ]
        out = (r_eval, r_map, neg_indices, req_indices)
        if cache_key is not None:
            self._r_prep_cache[cache_key] = out
            if len(self._r_prep_cache) > 2048:
                self._r_prep_cache.popitem(last=False)
        return out

    def prepare_r_plan(
        self,
        r_vectors: np.ndarray | torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> WannierRPlan:
        """Precompute device-resident lattice translation plan for zero-CPU-sync training/FD loops."""
        dev = pos_def.device if device is None else device
        dt = pos_def.dtype if dtype is None else dtype
        r_req = _integer_r_vectors(r_vectors)
        r_int, r_map, neg_indices, req_indices = self._prepare_eval_r_vectors(
            r_req, pos_def, cell_def
        )
        return WannierRPlan(
            r_tensor=torch.as_tensor(r_int, dtype=dt, device=dev),
            r_map=r_map,
            neg_t=torch.tensor(neg_indices, dtype=torch.long, device=dev),
            req_t=(
                torch.tensor(req_indices, dtype=torch.long, device=dev)
                if req_indices is not None
                else None
            ),
        )

    def forward(
        self,
        h_1: torch.Tensor,
        s_1: torch.Tensor,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        r_vectors: np.ndarray | torch.Tensor,
        *,
        r_plan: WannierRPlan | None = None,
    ) -> torch.Tensor:
        """Predict Hermitian real-space Wannier Hamiltonian H(R_cell) of shape (N_R, N_wann, N_wann)."""
        dtype = h_1.dtype
        device = h_1.device
        n_atoms = len(z)

        layout, n_wann = self.basis_spec.layout_for_z(z)
        z = z.to(device=device, dtype=torch.long)
        if pos_def.shape != (n_atoms, 3) or h_1.shape != (n_atoms, GROUPS[-1][-1].stop) or s_1.shape != (n_atoms, 64):
            raise ValueError("pos_def, h_1 and s_1 must match the atom count and feature dimensions.")
        if r_plan is not None:
            r_tensor = r_plan.r_tensor.to(device=device, dtype=dtype)
            r_map = r_plan.r_map
            neg_t = r_plan.neg_t.to(device=device)
            req_t = r_plan.req_t.to(device=device) if r_plan.req_t is not None else None
        else:
            r_req = _integer_r_vectors(r_vectors)
            r_int, r_map, neg_indices, req_indices = self._prepare_eval_r_vectors(
                r_req, pos_def, cell_def
            )
            r_tensor = torch.as_tensor(r_int, dtype=dtype, device=device)  # (Nr_eval, 3)
            neg_t = torch.tensor(neg_indices, dtype=torch.long, device=device)
            req_t = (
                torch.tensor(req_indices, dtype=torch.long, device=device)
                if req_indices is not None
                else None
            )
        n_r = r_tensor.shape[0]
        # Build (N_atoms, max_ell + 1) orbital start lookup table (-1 if shell absent)
        orb_table_cpu = np.full((n_atoms, self.max_ell + 1), -1, dtype=np.int64)
        for sl in layout:
            orb_table_cpu[sl.atom_idx, sl.ell] = sl.orb_start
        orb_table = torch.as_tensor(orb_table_cpu, dtype=torch.long, device=device)

        h_flat = h_1.new_zeros((n_r * n_wann * n_wann,))
        # Keep dH/du defined (exactly zero) for isolated atoms at/outside
        # the cutoff even when all upstream features are detached.
        if pos_def.requires_grad:
            h_flat = h_flat + 0.0 * pos_def.sum()
        z_emb = self.z_embed(z).to(dtype)

        # Evaluate all inter-atomic / periodic displacements within tb_cutoff first
        # so local coordination RBF density feeds into O(3)-invariant on-site level shift!
        shift_cart = r_tensor @ cell_def  # (Nr, 3)
        disp_all = (
            pos_def[None, None, :, :]
            + shift_cart[:, None, None, :]
            - pos_def[None, :, None, :]
        )  # (Nr, N, N, 3)
        dist_all = (disp_all.square().sum(dim=-1) + 1e-24).sqrt()  # (Nr, N, N)

        with torch.no_grad():
            valid_mask = (dist_all.detach() > 1e-8) & (dist_all.detach() < self.tb_cutoff)
            r_ids, i_ids, j_ids = torch.where(valid_mask)

        coord_env = h_1.new_zeros((n_atoms, 32))
        coord_weight = h_1.new_zeros((n_atoms, 1))
        local_z_sum = z_emb.clone()
        geom_cf: dict[int, torch.Tensor] = {
            cap_l: h_1.new_zeros((n_atoms, self.n_geom_ch, 2 * cap_l + 1))
            for cap_l in range(1, self.max_cap_l + 1)
        }
        sh = None
        if r_ids.numel() > 0:
            cart_vec = disp_all[r_ids, i_ids, j_ids]  # (P, 3) live autograd wrt pos_def & cell_def!
            cyc_vec = cart_vec[:, [1, 2, 0]]
            dist = (cyc_vec.square().sum(dim=-1) + 1e-24).sqrt()

            env = 0.5 * (1.0 + torch.cos(math.pi * (dist / self.tb_cutoff).clamp(max=1.0)))
            env = env * (dist < self.tb_cutoff).to(dtype)
            centers = self.rbf_centers.to(dtype)
            rbf = torch.exp(-self.rbf_gamma * (dist[:, None] - centers[None, :]) ** 2) * env[:, None]

            rz_pair = torch.cat([rbf, z_emb[j_ids] * env[:, None]], dim=-1)
            coord_env.index_add_(0, i_ids, self.coord_env_mlp(rz_pair) * (0.1 * env[:, None]))
            if self.local_context_only:
                coord_weight.index_add_(0, i_ids, env[:, None])
                local_z_sum.index_add_(0, i_ids, z_emb[j_ids] * env[:, None])

            sh = o3.spherical_harmonics(
                list(range(self.max_cap_l + 1)), cyc_vec, normalize=True, normalization="component"
            )  # (P, (max_cap_l + 1)^2)
            # Normalized by 0.05 so summed multipoles stay O(0.5) and preserve smooth dH/du slopes!
            cf_w = 0.05 * self.geom_cf_rad(rz_pair) * env[:, None]  # (P, n_geom_ch)
            for cap_l in range(1, self.max_cap_l + 1):
                sh_l = sh[:, cap_l * cap_l : (cap_l + 1) ** 2]  # (P, 2L+1)
                geom_cf[cap_l].index_add_(0, i_ids, cf_w[:, :, None] * sh_l[:, None, :])

        # O(3)- and supercell-invariant composition & packing features:
        # When `local_context_only=True` (slabs / 2D / nanoconfinement / dilute defects), replace
        # global cell-box `det(cell)/N` and global `mean_z_emb` with C^1-smooth cutoff-local
        # coordination packing density and neighbor-weighted composition (strictly vacuum-invariant!).
        if self.local_context_only:
            denom_w = 1.0 + coord_weight  # (N, 1) >= 1.0, C^1 across tb_cutoff
            mean_z_emb = local_z_sum / denom_w
            v_eff = 20.0 / denom_w
            vol_feat = torch.cat([0.2 * v_eff, 4.0 / v_eff], dim=-1)
        else:
            vol_atom = (torch.abs(torch.linalg.det(cell_def)) / float(n_atoms)).clamp(min=0.5)
            inv_vol = 4.0 / vol_atom
            vol_feat = torch.stack([0.2 * vol_atom, inv_vol]).unsqueeze(0).expand(n_atoms, 2)
            mean_z_emb = z_emb.mean(dim=0, keepdim=True).expand(n_atoms, -1)

        onsite_s = self.onsite_scalar_mlp(
            torch.cat([s_1, z_emb, mean_z_emb, coord_env, vol_feat], dim=-1)
        )
        delta_lvls = self.onsite_diag_mlp(onsite_s)  # (N, max_ell + 1)

        node_irreps_hop: dict[tuple[int, int], torch.Tensor] = {}
        node_irreps_on: dict[tuple[int, int], torch.Tensor] = {}
        for (cap_l, p), g_idx in GROUP_BY_LP.items():
            n_ch, _, _, sl = GROUPS[g_idx]
            if cap_l == 0 and p == 1:
                node_irreps_hop[(0, 1)] = onsite_s.unsqueeze(-1)
                node_irreps_on[(0, 1)] = onsite_s.unsqueeze(-1)
            else:
                base_ir = h_1[:, sl].reshape(n_atoms, n_ch, 2 * cap_l + 1)
                node_irreps_hop[(cap_l, p)] = base_ir
                if 1 <= cap_l <= self.max_cap_l and p == ((-1) ** cap_l):
                    node_irreps_on[(cap_l, p)] = torch.cat([base_ir, geom_cf[cap_l]], dim=1)
                else:
                    node_irreps_on[(cap_l, p)] = base_ir

        # 1. Fully vectorized On-site blocks at R = (0, 0, 0) grouped by (l1, l2)
        if (0, 0, 0) in r_map:
            r0_offset = r_map[(0, 0, 0)] * (n_wann * n_wann)
            base_lvls = self.onsite_level(z).to(dtype) + delta_lvls  # (N, max_ell + 1)
            for l1 in range(self.max_ell + 1):
                d1 = 2 * l1 + 1
                ar1 = torch.arange(d1, dtype=torch.long, device=device)
                for l2 in range(self.max_ell + 1):
                    d2 = 2 * l2 + 1
                    ar2 = torch.arange(d2, dtype=torch.long, device=device)
                    valid_a = (orb_table_cpu[:, l1] >= 0) & (orb_table_cpu[:, l2] >= 0)
                    if not np.any(valid_a):
                        continue
                    a_ids = torch.as_tensor(np.nonzero(valid_a)[0], dtype=torch.long, device=device)
                    req_p = (-1) ** (l1 + l2)
                    blk_e3 = h_1.new_zeros((len(a_ids), d1, d2))
                    for cap_l in range(abs(l1 - l2), l1 + l2 + 1):
                        if (cap_l, req_p) not in node_irreps_on:
                            continue
                        key = f"{l1}_{l2}_{cap_l}"
                        feat_l = node_irreps_on[(cap_l, req_p)][a_ids]
                        coeff_m = self.onsite_proj[key](feat_l.transpose(1, 2)).squeeze(-1)
                        w3j = getattr(self, f"w3j_{l1}_{l2}_{cap_l}").to(dtype)
                        blk_e3 = blk_e3 + torch.einsum("ijk,ak->aij", w3j, coeff_m)
                    blk_w90 = self._transform_to_w90(blk_e3, l1, l2)
                    if l1 == l2:
                        eye = torch.eye(d1, dtype=dtype, device=device)
                        blk_w90 = blk_w90 + base_lvls[a_ids, l1][:, None, None] * eye[None, :, :]
                    o1 = orb_table[a_ids, l1][:, None, None] + ar1[None, :, None]
                    o2 = orb_table[a_ids, l2][:, None, None] + ar2[None, None, :]
                    flat_on = (r0_offset + o1 * n_wann + o2).reshape(-1)
                    h_flat.index_add_(0, flat_on, blk_w90.reshape(-1))

        # 2. Fully vectorized Off-site hopping blocks grouped by (l1, l2) via single index_add_
        if r_ids.numel() > 0 and sh is not None:
            dir_scalars = []
            for ell in self.dir_inv_ells:
                ni_l = node_irreps_on[(ell, (-1) ** ell)]  # (N, ch_e, 2*ell+1)
                sh_l = sh[:, ell * ell : (ell + 1) ** 2]  # (P, 2*ell+1)
                fi = ni_l[i_ids]
                fj = ni_l[j_ids]
                proj_i = torch.einsum("pcm,pm->pc", fi, sh_l)
                proj_j = torch.einsum("pcm,pm->pc", fj, sh_l)
                dot_ij = (fi * fj).sum(dim=-1) / math.sqrt(2 * ell + 1)
                dir_scalars.append(
                    self.dir_proj[str(ell)](torch.cat([proj_i, proj_j, dot_ij], dim=-1))
                )

            inv_r = (1.5 / dist.clamp(min=0.4)) * env
            rad_feat = torch.cat([rbf, env[:, None], inv_r[:, None], *dir_scalars], dim=-1)
            pair_in = torch.cat([rad_feat, s_1[i_ids], s_1[j_ids], z_emb[i_ids], z_emb[j_ids]], dim=-1)
            amps = self.edge_mlp(pair_in) * env[:, None]  # (P, n_sk + n_env)
            n_sk = len(self.nat_hop_keys)
            sk_amps = amps[:, :n_sk]
            env_amps = amps[:, n_sk:]

            sk_idx_map = {k: idx for idx, k in enumerate(self.nat_hop_keys)}
            env_idx_map = {k: idx for idx, k in enumerate(self.env_hop_proj.keys())}

            n2 = n_wann * n_wann
            for l1 in range(self.max_ell + 1):
                d1 = 2 * l1 + 1
                o1_all = orb_table[i_ids, l1]
                ar1 = torch.arange(d1, dtype=torch.long, device=device)
                for l2 in range(self.max_ell + 1):
                    d2 = 2 * l2 + 1
                    o2_all = orb_table[j_ids, l2]
                    p_sub = torch.where((o1_all >= 0) & (o2_all >= 0))[0]
                    if p_sub.numel() == 0:
                        continue
                    ar2 = torch.arange(d2, dtype=torch.long, device=device)
                    req_p = (-1) ** (l1 + l2)
                    blk_p = h_1.new_zeros((p_sub.numel(), d1, d2))
                    i_sub = i_ids[p_sub]
                    j_sub = j_ids[p_sub]
                    for cap_l in range(abs(l1 - l2), l1 + l2 + 1):
                        w3j = getattr(self, f"w3j_{l1}_{l2}_{cap_l}").to(dtype)
                        f_lm = h_1.new_zeros((p_sub.numel(), 2 * cap_l + 1))

                        if (l1, l2, cap_l) in sk_idx_map:
                            a_col = sk_amps[p_sub, sk_idx_map[(l1, l2, cap_l)], None]
                            sh_sl = sh[p_sub, cap_l * cap_l : (cap_l + 1) ** 2]
                            f_lm = f_lm + a_col * sh_sl

                        ekey = f"{l1}_{l2}_{cap_l}"
                        if ekey in env_idx_map:
                            ni = node_irreps_hop[(cap_l, req_p)]
                            cat_ij = torch.cat([ni[i_sub], ni[j_sub]], dim=1)
                            proj_ij = self.env_hop_proj[ekey](cat_ij.transpose(1, 2)).squeeze(-1)
                            g_col = env_amps[p_sub, env_idx_map[ekey], None]
                            f_lm = f_lm + g_col * proj_ij

                        blk_p = blk_p + torch.einsum("ijk,pk->pij", w3j, f_lm)
                    blk_w90 = self._transform_to_w90(blk_p, l1, l2)  # (Pv, d1, d2)

                    rows = o1_all[p_sub][:, None, None] + ar1[None, :, None]
                    cols = o2_all[p_sub][:, None, None] + ar2[None, None, :]
                    r_sub = r_ids[p_sub][:, None, None]
                    flat_off = (r_sub * n2 + rows * n_wann + cols).reshape(-1)
                    h_flat.index_add_(0, flat_off, blk_w90.reshape(-1))

        h_raw = h_flat.view(n_r, n_wann, n_wann)

        # 3. Exact Conjugate-R Hermitian symmetrization: H(+R) = 0.5 * (H_raw(+R) + H_raw(-R)^T)
        h_sym = 0.5 * (h_raw + h_raw[neg_t].transpose(1, 2))
        if req_t is not None:
            return h_sym[req_t]
        return h_sym


def _mesh3(value, name: str) -> tuple[int, int, int]:
    try:
        dims = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain three positive integers") from exc
    if len(dims) != 3 or any(
        isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x <= 0 for x in dims
    ):
        raise ValueError(f"{name} must contain three positive integers")
    return tuple(map(int, dims))


def _epw_cell(atoms_or_cell: Atoms | np.ndarray) -> np.ndarray:
    if isinstance(atoms_or_cell, Atoms):
        if not len(atoms_or_cell) or not np.isfinite(atoms_or_cell.positions).all():
            raise ValueError("Expected a nonempty structure with finite positions.")
        atoms_or_cell = atoms_or_cell.cell.array
    cell = np.asarray(atoms_or_cell)
    if cell.shape != (3, 3) or cell.dtype.kind not in "iuf":
        raise ValueError("cell must be a real (3, 3) matrix.")
    cell = cell.astype(np.float64, copy=False)
    if not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
        raise ValueError("cell must be a finite nonsingular (3, 3) matrix.")
    return cell


def auto_epw_k_mesh(
    atoms_or_cell: Atoms | np.ndarray,
    *,
    target_dk: float = 0.16,
    vacuum_threshold_A: float = 15.0,
    min_periodic_k: int = 4,
    max_k: int = 24,
) -> tuple[int, int, int]:
    """Select a Gamma-centered grid from perpendicular heights and vacuum gaps.

    With coordinates, a nonperiodic axis or a circular gap of at least 7.5 Å
    uses Gamma alone. The height threshold applies only to a bare cell.
    """
    target_dk = _positive(target_dk, "target_dk")
    vacuum_threshold_A = _positive(vacuum_threshold_A, "vacuum_threshold_A")
    if (any(isinstance(n, bool) or not isinstance(n, Integral) for n in (min_periodic_k, max_k))
            or not 1 <= min_periodic_k <= max_k):
        raise ValueError("Expected integers satisfying 1 <= min_periodic_k <= max_k.")
    cell = _epw_cell(atoms_or_cell)
    # For ASE row vectors, column i of cell^-1 is b_i / (2 pi).
    inv = np.linalg.inv(cell)
    inverse_heights = np.linalg.norm(inv, axis=0)
    heights = 1.0 / inverse_heights
    if isinstance(atoms_or_cell, Atoms):
        frac = np.sort((atoms_or_cell.positions @ inv) % 1.0, axis=0)
        gaps = np.diff(frac, axis=0, append=frac[:1] + 1.0)
        vacuum = ~atoms_or_cell.pbc | (gaps.max(axis=0) * heights >= 7.5)
    else:
        vacuum = heights >= vacuum_threshold_A

    mesh = []
    for i, rl in enumerate(2.0 * math.pi * inverse_heights):
        if vacuum[i]:
            mesh.append(1)
            continue
        lower = int(min_periodic_k) if heights[i] < 12.0 else 1
        n = max(lower, math.ceil(min(max_k, float(rl) / target_dk)))
        if 3 < n < max_k and n % 2:
            n += 1
        mesh.append(n)
    return mesh[0], mesh[1], mesh[2]


def _real_tensor(value, device, dtype, name):
    # Avoid torch's default float32 rounding of Python lists on the way to float64.
    if not isinstance(value, torch.Tensor):
        value = np.asarray(value)
        if any(stride < 0 for stride in value.strides):
            value = value.copy()
    if (value.is_complex() if isinstance(value, torch.Tensor) else np.iscomplexobj(value)):
        raise ValueError(f"{name} must be real")
    result = torch.as_tensor(value, device=device, dtype=dtype)
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _hr_inputs(h_r, r_vectors, deg):
    if (h_r.ndim != 3 or min(h_r.shape) < 1 or h_r.shape[1] != h_r.shape[2]
            or h_r.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128)
            or not torch.isfinite(h_r).all()):
        raise ValueError("h_r must be finite floating or complex (Nr, Nw, Nw)")
    dtype = h_r.real.dtype
    r = _real_tensor(r_vectors, h_r.device, torch.float64, "r_vectors")
    d = _real_tensor(deg, h_r.device, torch.float64, "deg")
    if r.shape != (len(h_r), 3) or not torch.equal(r, r.round()):
        raise ValueError("r_vectors must contain integer lattice shifts of shape (Nr, 3)")
    if d.shape != (len(h_r),) or not (d > 0).all() or not torch.equal(d, d.round()):
        raise ValueError("deg must contain a positive integer for each R")
    return r.to(dtype), d.to(dtype)


def _bloch_matrices(h_r, r_vectors, deg, k_frac):
    r, d = _hr_inputs(h_r, r_vectors, deg)
    k = _real_tensor(k_frac, h_r.device, r.dtype, "k_frac")
    if k.ndim != 2 or k.shape[1] != 3 or not len(k):
        raise ValueError("k_frac must have shape (Nk, 3) with Nk > 0")
    # Reduce to the nearest quarter turn. This makes phases at exact TRIM
    # real even in float32 without detaching the derivative with respect to k.
    turns = 4 * (k @ r.T)
    quarter = turns.round()
    roots = torch.complex(r.new_tensor([1, 0, -1, 0]), r.new_tensor([0, 1, 0, -1]))
    phases = roots[quarter.long() % 4] * torch.polar(
        d.reciprocal().expand(len(k), -1), (math.pi / 2) * (turns - quarter)
    )
    hk = torch.einsum("kr,rmn->kmn", phases, h_r.to(phases.dtype))
    return (hk + hk.mH) * 0.5, phases, r


def bloch_eigvalsh_fast(
    h_r: torch.Tensor,
    r_vectors: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    k_frac: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """Differentiable Bloch eigenvalues (uses CPU LAPACK for small training batches on CUDA to avoid cuSOLVER sync)."""
    hk, _, _ = _bloch_matrices(h_r, r_vectors, deg, k_frac)
    if hk.is_cuda and hk.shape[-1] <= 64 and len(hk) <= 256:
        return torch.linalg.eigvalsh(hk.to("cpu")).to(hk.device)
    return torch.linalg.eigvalsh(hk)


def _spectrum_k_points(k_points: np.ndarray) -> np.ndarray:
    k = np.asarray(k_points)
    if (k.ndim != 2 or not len(k) or k.shape[1] != 3 or k.dtype.kind not in "iuf"
            or not np.isfinite(k).all()):
        raise ValueError("k_points must be a nonempty finite (Nk, 3) array.")
    return np.ascontiguousarray(k, dtype=np.float64)


def _band_spectrum_payload(
    atoms: Atoms, k_points: np.ndarray, dft_eigs: np.ndarray, *,
    fermi_eV: float, basis_spec: WannierBasisSpec | None, n_semicore_bands: int,
    num_wann: int | None = None, nelect_wannier: float | None = None,
) -> dict[str, Any]:
    """Package active eigenvalues in the original, unshifted energy frame."""
    cell = _epw_cell(atoms)
    k = _spectrum_k_points(k_points)
    eig = np.asarray(dft_eigs)
    if (eig.ndim != 2 or eig.shape[0] != len(k) or not eig.shape[1]
            or eig.dtype.kind not in "iuf" or not np.isfinite(eig).all()):
        raise ValueError("dft_eigs must be a finite (Nk, Nb_active) array with at least one active band.")
    if not math.isfinite(fermi_eV):
        raise ValueError("fermi_eV must be finite.")
    if (not isinstance(n_semicore_bands, Integral) or isinstance(n_semicore_bands, bool)
            or not 0 <= n_semicore_bands <= np.iinfo(np.int32).max):
        raise ValueError("n_semicore_bands must be a nonnegative integer.")
    if num_wann is None or nelect_wannier is None:
        if basis_spec is None:
            basis_spec = WannierBasisSpec.unified_multidomain(symbols=atoms.get_chemical_symbols())
        if num_wann is None:
            _, num_wann = basis_spec.layout_for_z(atoms.numbers)
        if nelect_wannier is None:
            nelect_wannier, _ = basis_spec.wannier_electrons_for_z(atoms.numbers)
    if (not isinstance(num_wann, Integral) or isinstance(num_wann, bool)
            or not 1 <= num_wann <= np.iinfo(np.int32).max):
        raise ValueError("num_wann must be a positive integer.")
    return dict(
        numbers=np.asarray(atoms.numbers, dtype=np.int32),
        cell=cell,
        scaled_positions=atoms.get_scaled_positions(wrap=True) % 1.0,
        k_points=k,
        dft_eigs=np.ascontiguousarray(eig, dtype=np.float64),
        fermi_eV=np.float64(fermi_eV),
        n_semicore_bands=np.int32(n_semicore_bands),
        num_wann=np.int32(num_wann),
        nelect_wannier=np.float64(_positive(nelect_wannier, "nelect_wannier")),
    )


def extract_band_spectrum_from_hr(
    atoms: Atoms,
    r_vectors: np.ndarray,
    deg: np.ndarray,
    h_r: np.ndarray,
    *,
    fermi_eV: float,
    k_points: np.ndarray | None = None,
    k_mesh: tuple[int, int, int] | str = "auto",
    basis_spec: WannierBasisSpec | None = None,
    n_semicore_bands: int = 0,
) -> dict[str, Any]:
    """Convert external MLWF matrices to gauge-invariant Stage 4 band targets.

    Strip the lowest n_semicore_bands from the source spectrum. The target
    basis determines num_wann and occupancy independently of the source width.
    Explicit fractional k points take precedence over the Gamma-centered mesh.
    """
    r, d, h = _validated_hr(r_vectors, deg, h_r)
    if (not isinstance(n_semicore_bands, Integral) or isinstance(n_semicore_bands, bool)
            or not 0 <= n_semicore_bands < h.shape[1]):
        raise ValueError("n_semicore_bands must be a nonnegative integer leaving at least one active band.")
    n_semicore_bands = int(n_semicore_bands)
    if k_points is None:
        auto = isinstance(k_mesh, str) and k_mesh == "auto"
        mesh = auto_epw_k_mesh(atoms) if auto else _mesh3(k_mesh, "k_mesh")
        k_points = np.indices(mesh, dtype=np.float64).reshape(3, -1).T / mesh
    k = _spectrum_k_points(k_points)
    # Bound the intermediate phase and Bloch matrices even for large grids.
    batch = max(1, 2_000_000 // (len(r) + h.shape[1] ** 2))
    hr = torch.from_numpy(np.ascontiguousarray(h))
    eig = np.empty((len(k), h.shape[1] - n_semicore_bands), dtype=np.float64)
    for start in range(0, len(k), batch):
        chunk = slice(start, start + batch)
        eig[chunk] = bloch_eigvalsh_fast(hr, r, d, k[chunk]).numpy()[:, n_semicore_bands:]
    return _band_spectrum_payload(
        atoms, k, eig, fermi_eV=fermi_eV, basis_spec=basis_spec, n_semicore_bands=n_semicore_bands,
    )


def write_band_spectrum_npz(
    out_npz: str | Path,
    atoms: Atoms,
    k_points: np.ndarray,
    dft_eigs: np.ndarray,
    *,
    fermi_eV: float,
    basis_spec: WannierBasisSpec | None = None,
    n_semicore_bands: int = 0,
    num_wann: int | None = None,
    nelect_wannier: float | None = None,
) -> dict[str, Any]:
    """Write already semicore-stripped bands and return JSON-ready manifest metadata."""
    payload = _band_spectrum_payload(
        atoms, k_points, dft_eigs, fermi_eV=fermi_eV, basis_spec=basis_spec,
        n_semicore_bands=n_semicore_bands, num_wann=num_wann, nelect_wannier=nelect_wannier,
    )
    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    return dict(
        band_npz=str(out), nsites=len(atoms), nkpts=len(payload["k_points"]),
        nbands_active=payload["dft_eigs"].shape[1], fermi_eV=float(payload["fermi_eV"]),
        n_semicore_bands=int(payload["n_semicore_bands"]), num_wann=int(payload["num_wann"]),
        nelect_wannier=float(payload["nelect_wannier"]),
    )


def _multiplets(eigs, tolerance):
    # A connected run of equal adjacent eigenvalues defines one projector.
    return torch.nn.functional.pad(
        (eigs.diff(dim=-1).abs() > tolerance).long().cumsum(-1), (1, 0)
    )


def _bloch_velocity_operators(h_r, r_vectors, deg, k_frac, cell, degeneracy_tol_eV=None):
    hk, phases, r = _bloch_matrices(h_r, r_vectors, deg, k_frac)
    cell = _real_tensor(cell, h_r.device, r.dtype, "cell")
    if cell.shape != (3, 3) or torch.linalg.det(cell).abs() == 0:
        raise ValueError("cell must be an invertible 3x3 matrix")
    # Center before diagonalization so a common energy offset does not set the
    # degeneracy threshold or degrade resolution at band crossings.
    center = hk.diagonal(dim1=-2, dim2=-1).real.mean(-1, keepdim=True)
    eig, u = torch.linalg.eigh(hk - torch.diag_embed(center.expand(-1, hk.size(-1))))
    if degeneracy_tol_eV is None:
        tolerance = 16 * torch.finfo(r.dtype).eps * eig.abs().amax(-1, keepdim=True).clamp_min(1.)
    elif math.isfinite(degeneracy_tol_eV) and degeneracy_tol_eV >= 0:
        tolerance = degeneracy_tol_eV
    else:
        raise ValueError("degeneracy_tol_eV must be finite and nonnegative")
    groups = _multiplets(eig, tolerance)
    dr = (1j * phases[:, :, None]) * (r @ cell)
    dh = torch.einsum("kra,rmn->kamn", dr, h_r.to(phases.dtype))
    v = u.mH[:, None] @ ((dh + dh.mH) * 0.5) @ u[:, None]
    same = groups[:, :, None] == groups[:, None, :]
    return eig + center, u, v.masked_fill(~same[:, None], 0) * (1e-10 / HBAR_EV_S), same, phases, cell


def _split_velocity_blocks(v, same, directions):
    """Simultaneously resolve ties in successive directional perturbations."""
    nk, _, nw, _ = v.shape
    identity = torch.eye(nw, dtype=v.dtype, device=v.device)
    rot = identity.expand(nk, -1, -1)
    # Diagonalize only nontrivial blocks. Batch equal-size multiplets across k.
    for direction in directions:
        ties = same.diagonal(offset=1, dim1=-2, dim2=-1)
        if not ties.any():
            break
        starts = (~torch.nn.functional.pad(ties, (1, 0))).nonzero()
        ends = (~torch.nn.functional.pad(ties, (0, 1))).nonzero()
        sizes = ends[:, 1] - starts[:, 1] + 1
        step = identity.expand(nk, -1, -1).clone()
        for size in sizes[sizes > 1].unique().tolist():
            k, left = starts[sizes == size].unbind(-1)
            ix = left[:, None] + torch.arange(size, device=v.device)
            idx = (k[:, None, None], ix[:, :, None], ix[:, None, :])
            block = v.permute(0, 2, 3, 1)[idx]
            perturbation = (block * direction).sum(-1)
            speeds, eigvecs = torch.linalg.eigh(perturbation)
            step[idx] = eigvecs
            tol = 32 * torch.finfo(speeds.dtype).eps * block.abs().amax((1, 2, 3))[:, None]
            ids = _multiplets(speeds, tol)
            same[idx] = ids[:, :, None] == ids[:, None, :]
        rot = rot @ step
        v = step.mH[:, None] @ v @ step[:, None]
    return rot, v


def bloch_bands_and_velocities(
    h_r: torch.Tensor,
    r_vectors: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    k_frac: torch.Tensor | np.ndarray,
    cell: torch.Tensor | np.ndarray,
    *,
    velocity_direction: torch.Tensor | np.ndarray | None = None,
    degeneracy_tol_eV: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return energies (eV), eigenvector columns and Cartesian velocities (m/s).

    At a crossing, diagonalize the projected velocity along velocity_direction
    (Cartesian, default first lattice vector), resolving residual ties along
    the cell axes. For noncommuting components only the longitudinal slopes
    are eigenvalues. The transverse entries are expectations in that basis.
    Transport uses the full projected operators, independent of this choice.
    Eigenvector gradients at exact degeneracies are not defined.
    """
    eig, vecs, v, same, _, axes = _bloch_velocity_operators(
        h_r, r_vectors, deg, k_frac, cell, degeneracy_tol_eV
    )
    if velocity_direction is not None:
        direction = _real_tensor(velocity_direction, axes.device, axes.dtype, "velocity_direction")
        if direction.shape != (3,) or direction.norm() == 0:
            raise ValueError("velocity_direction must be a nonzero Cartesian 3-vector")
        axes = torch.cat([direction[None], axes])
    if same.diagonal(offset=1, dim1=-2, dim2=-1).any():
        rot, v = _split_velocity_blocks(v, same, axes / axes.norm(dim=1, keepdim=True))
        vecs = vecs @ rot
    return eig, vecs, v.diagonal(dim1=-2, dim2=-1).real.transpose(1, 2)


def shift_hr_onsite_energy(
    r_vectors: np.ndarray | torch.Tensor,
    h_r: np.ndarray | torch.Tensor,
    energy_shift_eV: float,
    deg: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Add deg(0) * energy_shift_eV * I to the unique R=0 block without mutating H."""
    shift = float(energy_shift_eV)
    if not math.isfinite(shift):
        raise ValueError("energy_shift_eV must be finite")
    h = torch.as_tensor(h_r)
    r, d = _hr_inputs(h, r_vectors, np.ones(len(h)) if deg is None else deg)
    onsite = (r == 0).all(-1)
    if onsite.sum() != 1:
        raise ValueError("Expected exactly one R = (0, 0, 0) in r_vectors")
    out = h.clone()
    out.diagonal(dim1=-2, dim2=-1).add_((onsite * d * shift)[:, None])
    if not torch.isfinite(out).all():
        raise ValueError("energy shift overflowed the Hamiltonian dtype")
    return out if isinstance(h_r, torch.Tensor) else out.numpy()


def _smearing_scheme(scheme):
    name = str(scheme).strip().lower().replace("_", "-")
    if name not in ("gaussian", "fermi-dirac", "methfessel-paxton"):
        raise ValueError(f"Unsupported smearing scheme {scheme!r}")
    return name


def _positive(value, name, *, allow_zero=False):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        sign = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {sign}")
    return value


@torch.no_grad()
def solve_fermi_level(
    eigs: torch.Tensor | np.ndarray,
    nelect_wannier: float,
    smearing_eV: float = 0.20,
    scheme: str = "gaussian",
    spin_degeneracy: float = 2.0,
    k_weights: np.ndarray | torch.Tensor | None = None,
) -> dict[str, Any]:
    """Solve the weighted filling equation on the input device in float64.

    Gaussian uses exp(-x²)/sqrt(pi), x=(E-mu)/SIGMA. FD uses SIGMA=kBT.
    MP1 is continued locally from the Gaussian solution. Report the Gaussian
    fallback explicitly if the MP1 branch is unstable or fails to converge.
    """
    device = eigs.device if isinstance(eigs, torch.Tensor) else torch.device("cpu")
    e = _real_tensor(eigs, device, torch.float64, "eigs")
    if e.ndim != 2 or not e.numel():
        raise ValueError("eigs must have nonempty shape (Nk, Nw)")
    nk, nw = e.shape
    spin = _positive(spin_degeneracy, "spin_degeneracy")
    sigma = _positive(smearing_eV, "smearing_eV")
    target = float(nelect_wannier)
    if not math.isfinite(spin * nw) or not 0 < target < spin * nw:
        raise ValueError(f"nelect_wannier must lie strictly between 0 and {spin * nw}")
    requested = _smearing_scheme(scheme)
    if k_weights is None:
        wk = e.new_full((nk,), 1.0 / nk)
    else:
        wk = _real_tensor(k_weights, device, e.dtype, "k_weights")
        if wk.shape not in ((nk,), (nk, 1)) or (wk < 0).any() or not (wk > 0).any():
            raise ValueError("Invalid k_weights, expected Nk nonnegative weights of positive sum")
        wk = wk.reshape(-1) / wk.max()
        wk = wk / wk.sum()
        e, wk = e[wk > 0], wk[wk > 0]

    # Start at the zero-width weighted filling (midgap on a plateau). Use
    # dimensionless offsets from a nearby level even for extremely small SIGMA.
    energies, order = e.flatten().sort()
    weights = wk[:, None].expand_as(e).reshape(-1)[order] * spin
    cumulative = (weights.cumsum(0) if k_weights is not None else
                  torch.arange(1, weights.numel() + 1, device=device, dtype=e.dtype) * spin / nk)
    ix = min(int(torch.searchsorted(cumulative, e.new_tensor(target))), len(energies) - 1)
    pivot = float(energies[ix])
    eps = torch.finfo(e.dtype).eps
    tol = min(5e-13, 1e-10 * min(target, spin * nw - target))
    plateau_tol = 32 * eps * spin * nw
    for edge in (ix - 1, ix):
        # Prefix-scan roundoff on dense meshes is much larger than the
        # summation error in a pairwise reduction of the occupied weights.
        if 0 <= edge < len(energies) - 1 and abs(float(weights[:edge + 1].sum()) - target) <= plateau_tol:
            pivot = 0.5 * float(energies[edge]) + 0.5 * float(energies[edge + 1])
            break
    scaled = (energies - pivot) / sigma

    def evaluate(y, mode):
        x = scaled - y
        if mode == "fermi-dirac":
            tail = torch.sigmoid(-x.abs())
            f = torch.where(x >= 0, tail, 1 - tail)
            deriv = tail * (1 - tail)
        else:
            x = x.clamp(-30, 30)
            gaussian = torch.exp(-x.square()) / math.sqrt(math.pi)
            f = 0.5 * torch.erfc(x)
            deriv = gaussian
            if mode == "methfessel-paxton":
                f = f - 0.5 * x * gaussian
                deriv = (1.5 - x.square()) * gaussian
        return float((weights * f).sum()), float((weights * deriv).sum())

    mode = "fermi-dirac" if requested == "fermi-dirac" else "gaussian"
    y = 0.0
    lo, hi = -1.0, 1.0
    have_lower = have_upper = False
    # Expand locally instead of bisecting the (possibly enormous) bandwidth.
    for _ in range(128):
        n, slope = evaluate(y, mode)
        if abs(n - target) <= tol:
            break
        if n < target:
            lo, have_lower = y, True
            if not have_upper:
                hi = max(hi, 2 * y + 1)
        else:
            hi, have_upper = y, True
            if not have_lower:
                lo = min(lo, 2 * y - 1)
        candidate = y + (target - n) / slope if slope > 0 else math.inf
        y = candidate if lo < candidate < hi else 0.5 * (lo + hi)
    else:
        raise RuntimeError("Fermi solver failed to conserve the electron count")

    if requested == "methfessel-paxton":
        trial = y
        for _ in range(40):
            count, slope = evaluate(trial, requested)
            if slope <= 0:
                break
            if abs(count - target) <= tol:
                y, mode = trial, requested
                break
            step = (target - count) / slope
            # Do not jump to a remote root across an oscillatory MP tail.
            if abs(step) > 1 or abs(trial + step - y) > 1:
                break
            trial += step

    mu = pivot + sigma * y
    # Check the actual representable energy, not just a Newton iterate.
    n, slope = evaluate((mu - pivot) / sigma, mode)
    if (not math.isfinite(mu) or not math.isfinite(slope / sigma)
            or abs(n - target) > max(1e-10, tol) or slope < 0):
        raise RuntimeError("Cannot resolve the requested filling at this energy offset and smearing")
    return dict(
        fermi_eV=mu,
        nelect_target=target,
        nelect_integrated=n,
        dos_ef_total_states_eV_cell=slope / sigma,
        scheme=mode,
        requested_scheme=requested,
        fallback_used=mode != requested,
        smearing_eV=sigma,
    )


def allen_dynes_tc(
    omega_mev: np.ndarray | torch.Tensor,
    alpha2_f: np.ndarray | torch.Tensor,
    mu_star: float = 0.10,
) -> dict[str, float]:
    """Integrate a nonnegative Eliashberg spectrum on an increasing meV grid."""
    dev = omega_mev.device if isinstance(omega_mev, torch.Tensor) else torch.device("cpu")
    w = _real_tensor(omega_mev, dev, torch.float64, "omega_mev")
    a = _real_tensor(alpha2_f, dev, torch.float64, "alpha2_f")
    mu = _positive(mu_star, "mu_star", allow_zero=True)
    if (w.ndim != 1 or w.shape != a.shape or len(w) < 2 or w[0] < 0 or (w.diff() <= 0).any()
            or (a < 0).any() or (w[0] == 0 and a[0] != 0)):
        raise ValueError("Expected matching nonnegative spectra on a strictly increasing frequency grid")
    # Physical spectra vanish faster than linearly at the acoustic origin.
    positive = torch.where(w > 0, w, 1.)
    density = 2 * a / positive
    lam = float(torch.trapezoid(density, w))
    wlog = w2 = mc = 0.
    f1 = f2 = 1.
    if lam > 0:
        wlog = math.exp(float(torch.trapezoid(density * positive.log(), w)) / lam)
        w2 = math.sqrt(float(torch.trapezoid(density * w.square(), w)) / lam)
        ratio = w2 / wlog
        l1 = 2.46 * (1 + 3.8 * mu)
        l2 = 1.82 * (1 + 6.3 * mu) * ratio
        f1 = (1 + (lam / l1) ** 1.5) ** (1 / 3)
        f2 = 1 + (ratio - 1) * lam**2 / (lam**2 + l2**2)
        denominator = lam - mu * (1 + 0.62 * lam)
        if denominator > 0:
            mc = wlog * 1e-3 / (1.2 * KB_EV_PER_K) * math.exp(-1.04 * (1 + lam) / denominator)
    return dict(
        lambda_epc=lam, omega_log_meV=wlog, omega_log_K=wlog * 1e-3 / KB_EV_PER_K,
        omega_2_meV=w2, f1=f1, f2=f2, tc_mcmillan_K=mc, tc_allen_dynes_K=f1 * f2 * mc,
    )


def _project_force_constants(phi):
    """P sym(Phi) P, P = (I - 11^T/N) tensor I_3, in unweighted coordinates."""
    n = phi.shape[0] // 3
    blocks = ((phi + phi.T) * 0.5).reshape(n, 3, n, 3)
    blocks = blocks - blocks.mean(dim=2, keepdim=True)
    blocks = blocks - blocks.mean(dim=0, keepdim=True)
    result = blocks.reshape_as(phi)
    return (result + result.T) * 0.5


def _optical_modes(phi, masses):
    """Diagonalize only the complement of the three mass-weighted translations."""
    sqrt_m = masses.sqrt().repeat_interleave(3)
    translations = torch.eye(3, dtype=phi.dtype, device=phi.device).repeat(len(masses), 1)
    basis = torch.linalg.qr(sqrt_m[:, None] * translations, mode="complete").Q[:, 3:]
    basis = basis / sqrt_m[:, None]
    values, modes = torch.linalg.eigh(basis.T @ phi @ basis)
    if values.numel():
        # Exclude roundoff zero modes even when min_phonon_meV is set to zero.
        tol = torch.finfo(values.dtype).eps * len(phi) * values.abs().max()
        values = values.masked_fill(values.abs() <= tol, 0.)
    hw = values.sign() * values.abs().sqrt() * (1e3 * HBAR_EV_S / math.sqrt(AMU_TO_EV_S2_A2))
    return hw, basis @ modes


def _spectra(hw, lam, lam_tr):
    """Broaden d(lambda)/dw, then multiply by w/2, preserving both sum rules."""
    upper = max(float(hw.max()) if len(hw) else 0., 100.) + 25.
    grid = torch.linspace(0.01, upper, 500, device=hw.device, dtype=hw.dtype)
    if len(hw) == 0:
        return grid, torch.zeros_like(grid), torch.zeros_like(grid)
    # Include samples around very soft modes, independent of the largest frequency.
    width = (hw / 6).clamp_max(3.)
    narrow = width < 2 * (grid[1] - grid[0])
    if narrow.any():
        knots = torch.linspace(-5., 12., 69, device=hw.device, dtype=hw.dtype)
        local = hw[narrow, None] + width[narrow, None] * knots
        grid = torch.cat((grid, local.flatten())).unique(sorted=True)
    kernel = torch.exp(-0.5 * ((grid - hw[:, None]) / width[:, None]).square())
    kernel = 0.5 * grid * kernel / torch.trapezoid(kernel, grid, dim=1)[:, None]
    return grid, lam @ kernel, lam_tr @ kernel


@dataclass(frozen=True)
class _DynamicalCache:
    """An in-memory cache for changing the sampling of a fixed structure."""
    phi: torch.Tensor
    dh_du: torch.Tensor
    hr: torch.Tensor
    identity: tuple
    r_vectors: np.ndarray
    deg: np.ndarray

    # Preserve three-value unpacking for clients of the original API.
    def __iter__(self):
        return iter((self.phi, self.dh_du, self.hr))

    def __getitem__(self, index):
        return (self.phi, self.dh_du, self.hr)[index]


def _displacement_response(model, head, atoms, sc, step, cached):
    from .graph import build_crystal_graph

    ref = next(model.bridge.parameters())
    dev = ref.device
    n = len(atoms)
    _, nw = head.basis_spec.layout_for_z(atoms.numbers)
    # Both sides of each finite difference need the same lattice support.
    r, deg = enumerate_lattice_r_vectors(atoms.cell.array, head.tb_cutoff + step, atoms.positions)
    identity = (
        sc, atoms.cell.array.tobytes(), atoms.positions.tobytes(), atoms.numbers.tobytes(),
        atoms.get_masses().tobytes(), r.tobytes(), head.basis_spec.to_dict(), head.tb_cutoff, step,
        repr(model.config),
        tuple((id(p), p._version, p.dtype, p.device)
              for root in (model, head) for p in (*root.parameters(), *root.buffers())),
    )
    shape = (len(r), nw, nw)
    if cached is not None:
        if isinstance(cached, _DynamicalCache):
            if cached.identity != identity:
                raise ValueError("precomputed_dynamical structure, supercell, model or displacement mismatch")
        elif sc != (1, 1, 1):
            raise ValueError("precomputed_dynamical for a supercell requires cache metadata")
        elif not isinstance(cached, (tuple, list)) or len(cached) != 3:
            raise ValueError("Invalid precomputed_dynamical cache")
        raw_phi, raw_dh, raw_h = cached
        phi = _real_tensor(raw_phi, dev, torch.float64, "precomputed_dynamical phi")
        h = torch.as_tensor(raw_h, device=dev)
        dh = torch.as_tensor(raw_dh, device=dev)
        if (phi.shape != (3*n, 3*n) or h.shape != shape or dh.shape != (3*n, *shape)
                or not (dh.is_floating_point() or dh.is_complex())):
            raise ValueError(f"precomputed_dynamical shapes must be {(3*n, 3*n)}, {(3*n, *shape)}, {shape}")
    else:
        r_plan_fd = head.prepare_r_plan(
            r,
            torch.as_tensor(atoms.positions, dtype=ref.dtype, device=dev),
            torch.as_tensor(atoms.cell.array, dtype=ref.dtype, device=dev),
            device=dev,
            dtype=ref.dtype,
        )

        def evaluate(structure):
            graph = build_crystal_graph(structure, cutoff=model.config.cutoff, device=dev, dtype=ref.dtype)
            result = model.forward_graph(graph, compute_forces=True, compute_stress=False)
            h = head(
                result["h_1"], result["flow_info"]["s_1"], graph.z, graph.pos, graph.cell, r,
                r_plan=r_plan_fd,
            )
            return result["forces"].reshape(-1).double(), h

        _, h = evaluate(atoms)
        phi = torch.empty((3*n, 3*n), device=dev, dtype=torch.float64)
        dh = h.new_empty((3*n, *shape))
        for dof in range(3*n):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[divmod(dof, 3)] += step
            minus.positions[divmod(dof, 3)] -= step
            fp, hp = evaluate(plus)
            fm, hm = evaluate(minus)
            phi[dof] = (fm - fp) / (2 * step)
            dh[dof] = (hp - hm) / (2 * step)
    _hr_inputs(h, r, deg)
    if not torch.isfinite(phi).all() or not torch.isfinite(dh).all():
        raise ValueError("Nonfinite force constants or Wannier derivatives in dynamical response")
    phi = _project_force_constants(phi)
    # A uniform translation cannot change H in the co-moving atom basis.
    if not isinstance(cached, _DynamicalCache):
        blocks = dh.reshape(n, 3, *shape)
        dh = (blocks - blocks.mean(0, keepdim=True)).reshape_as(dh)
    return r, deg, _DynamicalCache(phi, dh, h, identity, r, deg)


def _fermi_surface(cache, r, deg, grid, cell, fermi, sigma, hw, zpe, temps, mesh_width, volume):
    """Folded-Gamma, per-spin double delta and spin-summed Drude weights."""
    _, dh, hr = cache
    nk = len(grid)
    nw = hr.size(-1)
    drude = grid.new_zeros((len(temps), 3, 3))
    dos = grid.new_zeros(())
    speed_sum = grid.new_zeros(())
    coupling, transport = torch.zeros_like(hw), torch.zeros_like(hw)
    # Bound workspace for the three complex velocity operators in large cells.
    for k in grid.split(max(1, 2_000_000 // (nw * nw))):
        eig, u, v, same, phases, _ = _bloch_velocity_operators(hr, r, deg, k, cell)
        # Make the weights exactly scalar within each numerical multiplet.
        de = eig.double() - fermi
        de = (same * de[:, None, :]).sum(-1) / same.sum(-1)
        delta = torch.exp(-(de / sigma).square()) / (math.sqrt(math.pi) * sigma)
        dos += delta.sum()
        # sum_m Re(Va_nm Vb_mn) = (Va Vb)_nn.real within the multiplet.
        vv = torch.einsum("kanm,kbnm->knab", v, v.conj()).real.double()
        speed_sum += (delta * vv.diagonal(dim1=-2, dim2=-1).sum(-1)).sum()
        for i, temp in enumerate(temps):
            width = math.hypot(KB_EV_PER_K * temp, mesh_width)
            tail = torch.sigmoid(-de.abs() / width)
            df = tail * (1 - tail) / width
            drude[i] += torch.einsum("kn,knab->ab", df, vv)
        pair = delta[:, :, None] * delta[:, None, :]
        for j, amp in enumerate(zpe.T):
            response = torch.einsum("d,drmn->rmn", amp.to(dh.dtype), dh)
            gk = torch.einsum("kr,rmn->kmn", phases, response.to(phases.dtype))
            g = u.mH @ ((gk + gk.mH) * 0.5) @ u
            coupling[j] += (g.abs().square() * pair).sum()
            # In a diagonal velocity basis [Va,g]_nm=(va_n-va_m)g_nm.
            # Its squared Frobenius norm is invariant under rotations within
            # either multiplet, even when their three Va do not commute.
            for va in v.unbind(1):
                comm = va @ g - g @ va
                transport[j] += (comm.abs().square() * pair).sum()

    # 2 e^2 / volume, with 1/e converting the derivative from 1/eV to 1/J.
    drude *= 2 * E_CHARGE_C / (volume * nk)
    dos_spin = float(dos) / nk
    if dos_spin <= 1e-12:
        return dos_spin, coupling.zero_(), transport.zero_(), drude.zero_()
    lam = 2 * coupling / (dos * hw * 1e-3)
    # 2/(N(EF) hw) times |dv|^2/(2 <v^2>_FS), with the same k weights.
    lam_tr = transport / (speed_sum * hw * 1e-3) if speed_sum > 0 else transport.zero_()
    return dos_spin, lam, lam_tr, drude


def _conductivity(temp, drude, w, spectrum, dos_spin):
    """Allen-Ziman scalar relaxation rate and conductivity in SI units."""
    kbt = KB_EV_PER_K * temp
    y = (0.5e-3 / kbt) * w
    thermal = (y / y.sinh()).square()
    rate_ev = 2 * math.pi * kbt * float(torch.trapezoid((2 * spectrum / w) * thermal, w))
    tensor = iso = rho = tau = None
    # None represents a divergent/undefined quantity in standards-compliant JSON.
    if dos_spin <= 1e-12 or drude.trace() <= 0:
        status = "no_fermi_surface" if dos_spin <= 1e-12 else "zero_drude_weight"
        tensor = torch.zeros_like(drude).tolist()
        iso = 0.
    elif rate_ev == 0:
        status = "no_epc_scattering"
        rho = 0.
    elif not math.isfinite((HBAR_EV_S / rate_ev) * max(float(drude.trace()), 1e15)):
        status = "scattering_below_resolution"
        rho = 0.
    else:
        status = "finite"
        tau = HBAR_EV_S / rate_ev
        conductivity = drude * tau
        tensor = conductivity.tolist()
        iso = float(conductivity.trace()) / 3
        rho = 1e8 / iso
    return dict(
        temperature_K=temp, transport_status=status, tau_epc_fs=None if tau is None else tau * 1e15,
        hbar_inv_tau_meV=1e3 * rate_ev, sigma_over_tau_S_m_s=drude.tolist(),
        sigma_isotropic_S_m=iso, resistivity_uOhm_cm=rho, sigma_tensor_S_m=tensor,
    )


@torch.no_grad()
def compute_epw_tc_and_conductivity(
    epc_model,
    wannier_head: EquivariantWannierHead,
    atoms: Atoms,
    fermi_eV: float | None = None,
    k_mesh: tuple[int, int, int] | list[int] | str | None = (16, 16, 16),
    supercell: tuple[int, int, int] = (1, 1, 1),
    temperatures_K: tuple[float, ...] = (100.0, 200.0, 250.0, 300.0),
    fs_smearing_eV: float = 0.20,
    mesh_broadening_eV: float = 0.08,
    disp_step_A: float = 0.008,
    min_phonon_meV: float = 18.0,
    mu_star_values: tuple[float, ...] = (0.10, 0.13),
    nelect_wannier: float | None = None,
    valence_override: dict[str, float] | str | None = None,
    fermi_scheme: str = "gaussian",
    fermi_smearing_eV: float = 0.20,
    precomputed_dynamical: _DynamicalCache | tuple[np.ndarray, torch.Tensor, torch.Tensor] | None = None,
    return_dynamical_cache: bool = False,
) -> dict[str, Any]:
    """Folded-Gamma harmonic EPC and isotropic Allen-Ziman relaxation on the model device.

    nelect_wannier refers to the input cell. The returned DOS, electron count,
    volume and k mesh refer to the repeated cell. An "auto" or None mesh is
    selected using the input cell before repetition. A supplied Fermi level must
    share the energy origin of H. The two Gaussian widths use VASP SIGMA.
    """
    from .graph import validate_periodic_atoms

    sc = _mesh3(supercell, "supercell")
    auto = k_mesh is None or (isinstance(k_mesh, str) and k_mesh == "auto")
    mesh = auto_epw_k_mesh(atoms) if auto else _mesh3(k_mesh, "k_mesh")
    step = _positive(disp_step_A, "disp_step_A")
    if wannier_head is None:
        raise ValueError("A Wannier head is required")
    if auto and not atoms.pbc.all():
        # The crystal graph is 3D periodic. A padded nonperiodic axis is
        # equivalent for local neighborhoods if no images reach either cutoff.
        heights = 1.0 / np.linalg.norm(np.linalg.inv(atoms.cell.array), axis=0)
        span = np.ptp(atoms.get_scaled_positions(wrap=False), axis=0)
        clearance = (1.0 - span) * heights
        radius = max(epc_model.config.cutoff, wannier_head.tb_cutoff) + step
        if np.any(clearance[~atoms.pbc] <= radius):
            raise ValueError("Nonperiodic axes need vacuum padding beyond the graph and Wannier cutoffs.")
        atoms = atoms.copy()
        atoms.pbc = True
    validate_periodic_atoms(atoms)
    sigma = _positive(fs_smearing_eV, "fs_smearing_eV")
    mesh_width = _positive(mesh_broadening_eV, "mesh_broadening_eV", allow_zero=True)
    cutoff = _positive(min_phonon_meV, "min_phonon_meV", allow_zero=True)
    temps = tuple(_positive(t, "temperatures_K") for t in temperatures_K)
    mus = tuple(_positive(mu, "mu_star_values", allow_zero=True) for mu in mu_star_values)
    if not temps or not mus or len({f"{mu:.2f}" for mu in mus}) != len(mus):
        raise ValueError("Require temperatures and distinct mu_star_values at two decimal places")
    scheme = _smearing_scheme(fermi_scheme)
    width = _positive(fermi_smearing_eV, "fermi_smearing_eV")
    if sum(x is not None for x in (fermi_eV, nelect_wannier, valence_override)) > 1:
        raise ValueError("fermi_eV, nelect_wannier and valence_override are mutually exclusive")
    if fermi_eV is not None and not math.isfinite(fermi_eV):
        raise ValueError("fermi_eV must be finite")
    ref = next(epc_model.bridge.parameters())
    head_param = next(wannier_head.parameters())
    if (ref.device, ref.dtype) != (head_param.device, head_param.dtype):
        raise ValueError("Model and Wannier head must share device and parameter dtype")
    dev = ref.device
    nelect = None
    source = "explicit"
    _, nw = wannier_head.basis_spec.layout_for_z(atoms.numbers)
    if fermi_eV is None:
        if nelect_wannier is None:
            filling, val_source = wannier_head.basis_spec.wannier_electrons_for_z(
                atoms.numbers, valence_override=valence_override
            )
            source = f"auto_{val_source}"
        else:
            filling = float(nelect_wannier)
            source = "auto_nelect_override"
        if not 0 < filling < 2 * nw:
            raise ValueError(f"nelect_wannier per input cell must lie strictly between 0 and {2*nw}")
        nelect = filling * math.prod(sc)

    if sc != (1, 1, 1):
        atoms = atoms.repeat(sc)
    masses = _real_tensor(atoms.get_masses(), dev, torch.float64, "atomic masses")
    if (masses <= 0).any():
        raise ValueError("Atomic masses must be positive")
    training = {m: m.training for root in (epc_model, wannier_head) for m in root.modules()}
    try:
        epc_model.eval()
        wannier_head.eval()
        r, deg, cache = _displacement_response(epc_model, wannier_head, atoms, sc, step, precomputed_dynamical)
    finally:
        for module, flag in training.items():
            module.training = flag

    optical, vectors = _optical_modes(cache.phi, masses)
    active = (optical > 0) & (optical >= cutoff)
    hw = optical[active]
    zpe = vectors[:, active] * (ZERO_POINT_PREFAC_A2_EV_AMU / (hw * 1e-3)).sqrt()
    grid = torch.cartesian_prod(*(torch.arange(n, dtype=torch.float64, device=dev) / n for n in mesh))
    solution = None
    if fermi_eV is None:
        batch = max(1, 2_000_000 // cache.hr.shape[-1]**2)
        eig = torch.cat([bloch_eigvalsh_fast(cache.hr, r, deg, k) for k in grid.split(batch)])
        solution = solve_fermi_level(eig, nelect, width, scheme)
        fermi_eV = solution["fermi_eV"]
    dos, lam, lam_tr, drude = _fermi_surface(
        cache, r, deg, grid, atoms.cell.array, float(fermi_eV), sigma, hw, zpe, temps,
        mesh_width, atoms.get_volume() * 1e-30,
    )
    w, spectrum, transport = _spectra(hw, lam, lam_tr)
    result = dict(
        fermi_eV=float(fermi_eV), fermi_source=source, fermi_solution=solution,
        nelect_wannier_cell=nelect, supercell=list(sc), k_mesh=list(mesh),
        fs_smearing_eV=sigma, mesh_broadening_eV=mesh_width,
        min_phonon_cutoff_meV=cutoff,
        N_EF_total_states_eV_cell=2 * dos,
        N_EF_per_atom_states_eV=2 * dos / len(atoms),
        phonon_frequencies_meV=torch.cat((optical, optical.new_zeros(3))).sort().values.tolist(),
        n_imaginary_optical_modes=int((optical < 0).sum()),
        n_soft_optical_modes_below_cutoff=int(((optical >= 0) & ~active).sum()),
        active_phonon_meV=hw.tolist(), mode_lambda=lam.tolist(), mode_lambda_transport=lam_tr.tolist(),
        superconductivity={f"mu_star_{mu:.2f}": allen_dynes_tc(w, spectrum, mu) for mu in mus},
        epc_conductivity_vs_T=[
            _conductivity(t, d, w, transport, dos) for t, d in zip(temps, drude)
        ],
        spectral_grid_meV=w.tolist(), alpha2_F=spectrum.tolist(), alpha2_F_transport=transport.tolist(),
    )
    if return_dynamical_cache:
        result["_dynamical_cache"] = cache
    return result
