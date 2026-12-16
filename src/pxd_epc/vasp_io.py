"""VASP I/O for High-Pressure Hydride Superconductors (OUTCAR, CHGCAR, Hard PAW POTCAR, DOSCAR).

Supports:
  - Pure-Python VASP5 CHGCAR(.gz) reading & writing.
  - Reciprocal-space PAW Superposition of Atomic Densities (SAD) from any POTCAR,
    explicitly supporting high-pressure hard pseudopotentials (`H_h`, `La`, `Y_sv`, `Ca_sv`).
  - VASP `OUTCAR` / `vasprun.xml` frame extraction for (atoms, energy, forces, stress).
  - VASP `DOSCAR` Fermi-level density of states N(E_F) extraction.
"""

from __future__ import annotations

import gzip
import itertools
import math
from pathlib import Path
import re

from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from ase.io import read as ase_read
import numpy as np
from scipy.fft import fftfreq, irfftn, rfftfreq
from scipy.interpolate import CubicSpline


def clean_vasp_species_symbol(token: str) -> str:
    """Normalize VASP tokens (e.g. 'H_h', 'Y_sv', 'La', 'H.5', 'Na_pv/6a2f') to element symbols."""
    base = token.strip().split("/")[0].split("_")[0]
    m = re.match(r"^([A-Za-z]{1,2})(?:[0-9.]*)$", base)
    if m:
        sym = m.group(1).capitalize()
        if sym in atomic_numbers:
            return sym
    if base in atomic_numbers:
        return base
    raise ValueError(f"Unrecognized VASP species symbol: {token!r}")


def _strip_vasp_comment(line: str) -> str:
    for sep in ("!", "#", "%"):
        idx = line.find(sep)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _split_potcar_blocks(potcar_path: str | Path) -> list[list[str]]:
    path = Path(potcar_path)
    text = path.read_text(encoding="latin1")
    blocks, cur = [], []
    for line in text.splitlines():
        cur.append(line)
        if line.strip().startswith("End of Dataset"):
            blocks.append(cur)
            cur = []
    if cur and (not blocks or any("atomic pseudo charge-density" in s for s in cur)):
        blocks.append(cur)
    if not blocks:
        raise ValueError(f"No PAW datasets found in {path}")
    return blocks


def _potcar_block_z_and_zval(lines: list[str]) -> tuple[int, float]:
    symbol = None
    for line in lines[:25]:
        m = re.search(r"VRHFIN\s*=\s*([A-Za-z]{1,2})[^:]*:", line)
        if m:
            cand = m.group(1).capitalize()
            if cand in atomic_numbers:
                symbol = cand
                break
    if symbol is None:
        for line in lines[:5]:
            toks = line.split()
            if len(toks) >= 2 and toks[0].upper().startswith(("PAW", "US")):
                symbol = clean_vasp_species_symbol(toks[1])
                break
    if symbol is None or symbol not in atomic_numbers:
        raise ValueError(f"Could not parse element from POTCAR header: {lines[:3]}")

    zval = float(atomic_numbers[symbol])
    for line in lines[:40]:
        m_z = re.search(r"ZVAL\s*=\s*([0-9.+EeDd-]+)", line)
        if m_z:
            zval = float(m_z.group(1).upper().replace("D", "E"))
            break
    return atomic_numbers[symbol], zval


def _parse_single_potcar_block(lines: list[str]) -> tuple[int, float, CubicSpline]:
    z_num, zval = _potcar_block_z_and_zval(lines)
    symbol = chemical_symbols[z_num]
    stripped = [s.strip() for s in lines]
    i_charge = stripped.index("atomic pseudo charge-density")
    i_nonloc = stripped.index("Non local Part", i_charge)
    # Some datasets include a separator/header immediately before the
    # nonlocal block, others end directly with the final row of charges.
    rows = stripped[i_charge + 1 : i_nonloc]
    if len(" ".join(rows[:-1]).split()) == 1000:
        rows = rows[:-1]
    vals = np.array(" ".join(rows).upper().replace("D", "E").split(), dtype=np.float64)
    if len(vals) != 1000:
        raise ValueError(f"Expected 1000 radial points for {symbol}, got {len(vals)}")
    i_local = stripped.index("local part")
    gmax = float(stripped[i_local + 1].upper().replace("D", "E"))
    spline = CubicSpline(
        np.arange(1001) * gmax / 1000.0,
        np.r_[vals, 0.0],
        bc_type=((1, 0.0), (1, 0.0)),
        extrapolate=False,
    )
    return z_num, zval, spline


def atomic_superposition(
    cell: np.ndarray,
    frac: np.ndarray,
    numbers: np.ndarray,
    shape: tuple[int, int, int],
    splines: dict[int, CubicSpline],
) -> np.ndarray:
    """Exact reciprocal-space PAW superposition of atomic densities in e/A^3."""
    cell = np.asarray(cell, dtype=np.float64)
    frac = np.asarray(frac, dtype=np.float64)
    numbers = np.asarray(numbers, dtype=int)
    shape = tuple(int(s) for s in shape)

    ax = [np.rint(fftfreq(n) * n) for n in shape[:2]] + [
        np.rint(rfftfreq(shape[-1]) * shape[-1])
    ]
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    j, k = np.meshgrid(ax[1], ax[2], indexing="ij")
    coeff = np.zeros((shape[0], *j.shape), dtype=np.complex128)
    for z in np.unique(numbers):
        form = splines[int(z)]
        xyz = frac[numbers == z]
        tx, ty, tz = [
            np.exp(-2j * np.pi * q[:, None] * px) for q, px in zip(ax, xyz.T)
        ]
        for i, x in enumerate(ax[0]):
            ks = (
                x * reciprocal[0]
                + j[..., None] * reciprocal[1]
                + k[..., None] * reciprocal[2]
            )
            phase = np.einsum("a,ya,za->yz", tx[i], ty, tz, optimize=False)
            coeff[i] += np.nan_to_num(form(np.linalg.norm(ks, axis=-1))) * phase
    vol = abs(float(np.linalg.det(cell)))
    sad = irfftn(coeff, s=shape, axes=(0, 1, 2)) * (math.prod(shape) / vol)
    return sad.astype(np.float32)


def compute_sad_from_potcar(
    atoms: Atoms, shape: tuple[int, int, int], potcar_path: str | Path
) -> tuple[np.ndarray, float]:
    """Return (sad_density_e_A3, total_valence_nelect) for `atoms` from VASP POTCAR."""
    blocks = [_parse_single_potcar_block(b) for b in _split_potcar_blocks(potcar_path)]
    frac = atoms.get_scaled_positions(wrap=True)
    nums = np.asarray(atoms.numbers, dtype=int)

    # Group contiguous species runs
    runs = []
    pos = 0
    for z_val, grp in itertools.groupby(nums.tolist()):
        cnt = len(list(grp))
        runs.append((int(z_val), np.arange(pos, pos + cnt, dtype=int)))
        pos += cnt

    if len(blocks) == len(runs) and [b[0] for b in blocks] == [r[0] for r in runs]:
        group_ids = np.empty(len(atoms), dtype=int)
        block_splines = {}
        nelect = 0.0
        for g_idx, ((_, zval, sp), (_, idxs)) in enumerate(zip(blocks, runs), start=1):
            group_ids[idxs] = g_idx
            block_splines[g_idx] = sp
            nelect += zval * len(idxs)
        sad = atomic_superposition(
            atoms.cell.array, frac, group_ids, shape, block_splines
        )
        return sad, float(nelect)

    seen_z: set[int] = set()
    for z, _, _ in blocks:
        if z in seen_z:
            raise ValueError(
                f"POTCAR {potcar_path} contains multiple distinct PAW blocks for Z={z} "
                f"({chemical_symbols[z]}), which cannot be mapped uniquely when atoms are not "
                "ordered in matching contiguous species blocks."
            )
        seen_z.add(z)

    splines = {z: sp for z, _, sp in blocks}
    zvals = {z: zv for z, zv, _ in blocks}
    missing_z = sorted({int(z) for z in nums if int(z) not in zvals})
    if missing_z:
        miss_str = ", ".join(f"{chemical_symbols[z]}(Z={z})" for z in missing_z)
        raise ValueError(
            f"POTCAR {potcar_path} is missing PAW dataset(s) for structure element(s): {miss_str}"
        )
    nelect = sum(zvals[int(z)] for z in nums)
    sad = atomic_superposition(atoms.cell.array, frac, nums, shape, splines)
    return sad, float(nelect)


def _read_vasp_header_from_stream(f, path: Path) -> tuple[Atoms, np.ndarray]:
    _comment = next(f)
    scale_tokens = [float(x) for x in _strip_vasp_comment(next(f)).split()]
    lat = np.array(
        [list(map(float, _strip_vasp_comment(next(f)).split()[:3])) for _ in range(3)],
        dtype=np.float64,
    )
    if len(scale_tokens) == 1:
        sc = scale_tokens[0]
        if sc < 0.0:
            s_val = ((-sc) / abs(float(np.linalg.det(lat)))) ** (1.0 / 3.0)
        else:
            s_val = sc
        scale_vec = np.array([s_val, s_val, s_val], dtype=np.float64)
    else:
        scale_vec = np.asarray(scale_tokens[:3], dtype=np.float64)
    lat = lat * scale_vec[None, :]

    line5 = _strip_vasp_comment(next(f)).split()
    symbols = [clean_vasp_species_symbol(tok) for tok in line5]
    counts = list(map(int, _strip_vasp_comment(next(f)).split()))
    numbers = [atomic_numbers[s] for s, c in zip(symbols, counts) for _ in range(c)]
    natoms = len(numbers)

    coord_line = _strip_vasp_comment(next(f))
    if coord_line.lower().startswith("s"):
        coord_line = _strip_vasp_comment(next(f))
    is_direct = coord_line.lower().startswith("d")
    coords = np.array(
        [
            list(map(float, _strip_vasp_comment(next(f)).split()[:3]))
            for _ in range(natoms)
        ],
        dtype=np.float64,
    )
    if is_direct:
        atoms = Atoms(numbers=numbers, scaled_positions=coords, cell=lat, pbc=True)
    else:
        atoms = Atoms(
            numbers=numbers, positions=coords * scale_vec[None, :], cell=lat, pbc=True
        )
    return atoms, lat


def read_chgcar_header(path: str | Path) -> tuple[Atoms, tuple[int, int, int]]:
    """Read only the POSCAR header and `(Nx, Ny, Nz)` grid shape from VASP5 CHGCAR(.gz)."""
    p = Path(path)
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rt", encoding="latin1") as f:
        atoms, _ = _read_vasp_header_from_stream(f, p)
        line = next(f)
        while not _strip_vasp_comment(line):
            line = next(f)
        toks = _strip_vasp_comment(line).split()
        if len(toks) < 3:
            raise ValueError(f"Malformed CHGCAR grid dimension line in {p}: {line!r}")
        shape = tuple(int(x) for x in toks[:3])
        if any(s <= 0 for s in shape):
            raise ValueError(f"Non-positive CHGCAR grid dimensions {shape} in {p}")
    return atoms, shape


def _read_chgcar_grid_floats(f, n: int, path: Path) -> np.ndarray:
    """Parse `n` whitespace-separated grid floats in C batches without reading trailing PAW blocks."""
    if n <= 0:
        raise ValueError(f"Non-positive CHGCAR voxel count {n} in {path}")
    raw = np.empty(n, dtype=np.float64)
    filled = 0
    cols = 0

    while filled < n:
        rem = n - filled
        if cols > 0 and rem >= 2 * cols:
            n_lines = min(8192, rem // cols)
            lines_buf = list(itertools.islice(f, n_lines))
            if not lines_buf:
                break
            try:
                vals = np.fromstring("".join(lines_buf), dtype=np.float64, sep=" ")
            except ValueError:
                vals = None
            if vals is not None and 0 < vals.size <= rem:
                raw[filled : filled + vals.size] = vals
                filled += int(vals.size)
                continue
            for ln in lines_buf:
                if filled >= n:
                    break
                for tok in ln.split():
                    try:
                        raw[filled] = float(tok)
                    except ValueError as exc:
                        raise ValueError(f"Incomplete or nonfinite CHGCAR grid in {path}") from exc
                    filled += 1
                    if filled >= n:
                        break
        else:
            try:
                ln = next(f)
            except StopIteration:
                break
            toks = ln.split()
            if not toks:
                continue
            if cols == 0:
                cols = len(toks)
            take = toks[:rem]
            try:
                vals = np.array([float(x) for x in take], dtype=np.float64)
            except ValueError as exc:
                raise ValueError(f"Incomplete or nonfinite CHGCAR grid in {path}") from exc
            raw[filled : filled + vals.size] = vals
            filled += int(vals.size)

    if filled != n or not np.isfinite(raw).all():
        raise ValueError(f"Incomplete or nonfinite CHGCAR grid in {path}")
    return raw


def read_chgcar(path: str | Path) -> tuple[Atoms, np.ndarray]:
    """Read VASP5 CHGCAR(.gz) -> (Atoms, total_density_e_per_A3) with shape (Nx, Ny, Nz)."""
    p = Path(path)
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rt", encoding="latin1") as f:
        atoms, lat = _read_vasp_header_from_stream(f, p)
        line = next(f)
        while not _strip_vasp_comment(line):
            line = next(f)
        toks = _strip_vasp_comment(line).split()
        if len(toks) < 3:
            raise ValueError(f"Malformed CHGCAR grid dimension line in {p}: {line!r}")
        shape = tuple(int(x) for x in toks[:3])
        if any(s <= 0 for s in shape):
            raise ValueError(f"Non-positive CHGCAR grid dimensions {shape} in {p}")
        n = math.prod(shape)
        raw = _read_chgcar_grid_floats(f, n, p)
    vol = abs(float(np.linalg.det(lat)))
    density = (raw.reshape(shape, order="F") / vol).astype(np.float32)
    return atoms, density


def write_chgcar(
    path: str | Path,
    atoms: Atoms,
    density_e_a3: np.ndarray,
    comment: str = "PxD-EPC predicted valence charge density",
):
    """Write VASP5 CHGCAR(.gz) with Fortran column-major `V * rho` values."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    vol = abs(float(np.linalg.det(atoms.cell.array)))
    v_rho = np.asarray(density_e_a3, dtype=np.float64).ravel(order="F") * vol
    nx, ny, nz = density_e_a3.shape

    # Group contiguous species blocks
    symbols, counts = [], []
    for z_val, grp in itertools.groupby(atoms.numbers.tolist()):
        symbols.append(chemical_symbols[int(z_val)])
        counts.append(len(list(grp)))

    frac = atoms.get_scaled_positions(wrap=True)
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "wt", encoding="ascii", newline="\n") as f:
        f.write(f"{comment}\n")
        f.write("   1.00000000000000\n")
        for row in atoms.cell.array:
            f.write(f"  {row[0]:20.12f} {row[1]:20.12f} {row[2]:20.12f}\n")
        f.write("  " + "  ".join(symbols) + "\n")
        f.write("  " + "  ".join(map(str, counts)) + "\n")
        f.write("Direct\n")
        for s in frac:
            f.write(f"  {s[0]:16.12f} {s[1]:16.12f} {s[2]:16.12f}\n")
        f.write(f"\n  {nx}  {ny}  {nz}\n")
        for start in range(0, v_rho.size, 5):
            chunk = v_rho[start : start + 5]
            f.write(" " + " ".join(f"{val:18.11E}" for val in chunk) + "\n")


def read_vasp_trajectory_frames(
    path: str | Path,
    index: str = ":",
    force_consistent_energy: bool = True,
) -> list[dict[str, object]]:
    """Parse VASP OUTCAR or vasprun.xml into dicts with (atoms, energy, free_energy, energy_sigma0, forces, stress).

    Under metallic smearing (e.g. Methfessel-Paxton `ISMEAR=1, SIGMA=0.20`), Hellmann-Feynman
    forces are the exact analytical derivative of the electronic free energy (`TOTEN`,
    `force_consistent=True`) rather than the `sigma -> 0` extrapolated energy. Both columns
    are preserved, and `energy` defaults to `free_energy` when `force_consistent_energy=True`.
    """
    frames = ase_read(str(path), index=index)
    if isinstance(frames, Atoms):
        frames = [frames]

    parsed = []
    for atoms in frames:
        clean_atoms = atoms.copy()
        clean_atoms.set_constraint([])
        rec: dict[str, object] = dict(atoms=clean_atoms)
        e_sigma0 = None
        e_free = None
        try:
            e_sigma0 = float(atoms.get_potential_energy(force_consistent=False))
        except Exception:
            try:
                e_sigma0 = float(atoms.get_potential_energy())
            except Exception:
                e_sigma0 = None
        try:
            e_free = float(atoms.get_potential_energy(force_consistent=True))
        except Exception:
            e_free = e_sigma0
        rec["free_energy"] = e_free
        rec["energy_sigma0"] = e_sigma0
        rec["energy"] = (
            e_free
            if (force_consistent_energy and e_free is not None)
            else e_sigma0
        )
        try:
            # Always read true Hellmann-Feynman forces (apply_constraint=False) so VASP
            # `Selective dynamics` (`FixAtoms` on frozen nanotube walls) never zeros out real forces!
            rec["forces"] = np.asarray(
                atoms.get_forces(apply_constraint=False), dtype=np.float32
            )
        except Exception:
            rec["forces"] = None
        try:
            rec["stress"] = np.asarray(atoms.get_stress(voigt=True), dtype=np.float32)
        except Exception:
            rec["stress"] = None
        parsed.append(rec)
    return parsed


def read_doscar_fermi_dos(doscar_path: str | Path) -> float:
    """Extract total electronic DOS at Fermi level N(E_F) (states / eV / cell) from VASP DOSCAR."""
    lines = Path(doscar_path).read_text(encoding="latin1").splitlines()
    if len(lines) < 7:
        raise ValueError(f"Invalid VASP DOSCAR: {doscar_path}")
    header = lines[5].split()
    if len(header) < 4:
        raise ValueError(f"Malformed DOSCAR header line in {doscar_path}: {lines[5]!r}")
    nedos = int(header[2])
    e_fermi = float(header[3])
    if nedos <= 0 or len(lines) < 6 + nedos:
        raise ValueError(
            f"Truncated VASP DOSCAR {doscar_path}: expected {nedos} DOS rows after line 6, "
            f"found {max(0, len(lines) - 6)}"
        )

    energies, total_dos = [], []
    for line in lines[6 : 6 + nedos]:
        toks = [float(x) for x in line.split()]
        energies.append(toks[0])
        # Non-spin-polarized: [E, DOS, int_DOS]; spin-polarized: [E, DOS_up, DOS_dn, ...]
        if len(toks) >= 5:
            total_dos.append(toks[1] + toks[2])
        else:
            total_dos.append(toks[1])

    e_arr = np.asarray(energies, dtype=np.float64)
    d_arr = np.asarray(total_dos, dtype=np.float64)
    if e_fermi < e_arr[0] - 1e-4 or e_fermi > e_arr[-1] + 1e-4:
        raise ValueError(
            f"Fermi energy {e_fermi:.4f} eV lies outside DOSCAR energy window "
            f"[{e_arr[0]:.4f}, {e_arr[-1]:.4f}] eV in {doscar_path}"
        )
    return float(np.interp(e_fermi, e_arr, d_arr))
