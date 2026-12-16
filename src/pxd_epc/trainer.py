"""Asymmetric Coupled Trainer for PxD-EPC on Hydride Superconductor Datasets.

Jointly trains / fine-tunes the bidirectional `R <-> rho <-> (E, F, stress)` loop across
heterogeneous VASP collections:
  - Force/Energy/Stress-only frames (e.g. thousands of AIMD / SSCHA high-pressure configurations)
  - Full electronic + mechanical frames (`CHGCAR` + `POTCAR` + `OUTCAR` + optional `DOSCAR`)
  - Paired phonon-displacement frames (`ref_id` linking R + u to R_0) with direct supervision
    on both charge redistribution `Delta rho(r)` and force response `Delta F` (dynamical matrix)!
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.io import read as ase_read
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from .graph import (
    DifferentiableCrystalGraph,
    ProbeMesh,
    build_crystal_graph,
    find_periodic_neighbors,
    minimum_image_displacement,
)
from .model import PxDEPCModel
from .physical_basis import AnalyticalPhysicalBasisDecoder
from .sadl import (
    SusceptibilitySADLLoss,
    extract_invariant_electronic_features,
    extract_polar_susceptibility_features,
    representation_diagnostics,
)
from .vasp_io import (
    compute_sad_from_potcar,
    read_chgcar,
    read_chgcar_header,
    read_doscar_fermi_dos,
    read_vasp_trajectory_frames,
)


@dataclass
class HydrideSample:
    """Single structural / electronic training record (supports partial labels)."""

    sample_id: str
    atoms: Atoms
    energy: float | None = None  # eV
    forces: np.ndarray | None = None  # (N, 3) eV / A
    stress: np.ndarray | None = None  # (6,) Voigt eV / A^3
    deform_density: np.ndarray | None = None  # (Nx, Ny, Nz) e / A^3 (rho - SAD)
    nelect: float | None = None  # total valence electrons N_e
    dos_ef: float | None = None  # states / eV / unit cell
    ref_id: str | None = None  # optional equilibrium reference ID for paired Delta_rho / Delta_F
    split: str = "train"  # "train", "val", or "test"

    @property
    def volume(self) -> float:
        return abs(float(np.linalg.det(self.atoms.cell.array)))


ALLOWED_SPLITS = ("train", "val", "test")
_SPLIT_RANK = {"train": 0, "val": 1, "test": 2}


def assert_structures_compatible(
    atoms_a: Atoms,
    atoms_b: Atoms,
    sample_id: str,
    cell_atol: float = 1e-3,
    pos_atol: float = 1e-3,
) -> None:
    """Verify species sequence, lattice vectors, and periodic coordinates match between OUTCAR and CHGCAR."""
    if len(atoms_a) != len(atoms_b) or not np.array_equal(atoms_a.numbers, atoms_b.numbers):
        raise ValueError(
            f"Sample {sample_id!r}: species/atom-count mismatch between mechanical and CHGCAR structures "
            f"({atoms_a.get_chemical_formula()} vs {atoms_b.get_chemical_formula()})"
        )
    if not np.allclose(atoms_a.cell.array, atoms_b.cell.array, atol=cell_atol):
        max_dc = float(np.max(np.abs(atoms_a.cell.array - atoms_b.cell.array)))
        raise ValueError(
            f"Sample {sample_id!r}: lattice mismatch between mechanical and CHGCAR structures "
            f"(max |d_cell| = {max_dc:.6f} A > {cell_atol} A)"
        )
    u_mic = minimum_image_displacement(
        atoms_a.positions, atoms_b.positions, atoms_a.cell.array
    )
    dcart = np.linalg.norm(u_mic, axis=1)
    max_dr = float(np.max(dcart)) if dcart.size else 0.0
    if max_dr > pos_atol:
        raise ValueError(
            f"Sample {sample_id!r}: atomic position mismatch between mechanical and CHGCAR structures "
            f"(max periodic displacement = {max_dr:.6f} A > {pos_atol} A)"
        )


def validate_samples_dataset(samples: list[HydrideSample]) -> None:
    """Precheck unique IDs, valid splits, label shapes/finiteness, cross-split leakage, and paired `ref_id` compatibility."""
    by_id: dict[str, HydrideSample] = {}
    for s in samples:
        if s.sample_id in by_id:
            raise ValueError(f"Duplicate sample_id in dataset: {s.sample_id!r}")
        if s.split not in ALLOWED_SPLITS:
            raise ValueError(
                f"Invalid split {s.split!r} on sample {s.sample_id!r}; "
                f"expected one of {ALLOWED_SPLITS}"
            )
        n_at = len(s.atoms)
        if n_at == 0:
            raise ValueError(f"Sample {s.sample_id!r}: structure contains zero atoms")
        if s.energy is not None and not math.isfinite(float(s.energy)):
            raise ValueError(
                f"Sample {s.sample_id!r}: non-finite energy label {s.energy!r}"
            )
        if s.forces is not None:
            f_arr = np.asarray(s.forces)
            if f_arr.ndim != 2 or f_arr.shape != (n_at, 3) or not np.isfinite(f_arr).all():
                raise ValueError(
                    f"Sample {s.sample_id!r}: invalid forces label (shape={f_arr.shape}, "
                    f"finite={bool(np.isfinite(f_arr).all())}); expected finite ({n_at}, 3)"
                )
        if s.stress is not None:
            st_arr = np.asarray(s.stress)
            if st_arr.ndim != 1 or st_arr.shape != (6,) or not np.isfinite(st_arr).all():
                raise ValueError(
                    f"Sample {s.sample_id!r}: invalid stress label (shape={st_arr.shape}, "
                    f"finite={bool(np.isfinite(st_arr).all())}); expected finite (6,)"
                )
        if s.deform_density is not None:
            rho_arr = np.asarray(s.deform_density)
            if rho_arr.ndim != 3 or rho_arr.size == 0 or not np.isfinite(rho_arr).all():
                raise ValueError(
                    f"Sample {s.sample_id!r}: invalid deform_density label (shape={rho_arr.shape}, "
                    f"finite={bool(np.isfinite(rho_arr).all())}); expected finite non-empty 3D grid"
                )
        if s.dos_ef is not None and (not math.isfinite(float(s.dos_ef)) or float(s.dos_ef) < 0.0):
            raise ValueError(
                f"Sample {s.sample_id!r}: invalid dos_ef={s.dos_ef!r}; expected finite >= 0"
            )
        if s.nelect is not None and (not math.isfinite(float(s.nelect)) or float(s.nelect) <= 0.0):
            raise ValueError(
                f"Sample {s.sample_id!r}: invalid nelect={s.nelect!r}; expected finite > 0"
            )
        by_id[s.sample_id] = s

    ref_clear_05_cache: dict[tuple[str, int], bool] = {}
    for s in samples:
        if s.ref_id is None:
            continue
        if s.ref_id not in by_id:
            raise ValueError(
                f"Sample {s.sample_id!r} references missing ref_id={s.ref_id!r}"
            )
        if s.ref_id == s.sample_id:
            raise ValueError(
                f"Sample {s.sample_id!r} cannot reference itself via ref_id"
            )
        rs = by_id[s.ref_id]
        if _SPLIT_RANK[rs.split] > _SPLIT_RANK[s.split]:
            raise ValueError(
                f"Cross-split label leakage: {s.split!r} sample {s.sample_id!r} "
                f"cannot reference {rs.split!r} sample {s.ref_id!r}"
            )
        if len(s.atoms) != len(rs.atoms) or not np.array_equal(
            s.atoms.numbers, rs.atoms.numbers
        ):
            raise ValueError(
                f"Paired species/order mismatch: sample {s.sample_id!r} "
                f"({s.atoms.get_chemical_formula()}, Z={s.atoms.numbers.tolist()}) cannot pair with "
                f"ref_id={s.ref_id!r} ({rs.atoms.get_chemical_formula()}, Z={rs.atoms.numbers.tolist()})"
            )
        if not np.allclose(s.atoms.cell.array, rs.atoms.cell.array, atol=1e-3):
            max_dc = float(np.max(np.abs(s.atoms.cell.array - rs.atoms.cell.array)))
            raise ValueError(
                f"Paired lattice mismatch between sample {s.sample_id!r} and ref_id={s.ref_id!r} "
                f"(max |d_cell| = {max_dc:.6f} A > 1e-3 A; paired Delta_F and fixed-voxel Delta_rho "
                "require matching unit-cell lattice vectors)"
            )
        # Verify identical-species atom indexing matches the minimum-displacement assignment.
        # Exact triangle-inequality fast path: if 2 * max_i ||u_i|| < 0.5 A and all same-species
        # reference sites are separated by > 0.5 A, then every off-diagonal MIC distance strictly
        # exceeds its row diagonal, making the identity permutation uniquely optimal without O(M^3) assignment.
        s_pos = np.asarray(s.atoms.positions, dtype=np.float64)
        rs_pos = np.asarray(rs.atoms.positions, dtype=np.float64)
        cell_arr = np.asarray(s.atoms.cell.array, dtype=np.float64)
        u_diag_all = minimum_image_displacement(s_pos, rs_pos, cell_arr)
        u_norms_all = np.linalg.norm(u_diag_all, axis=1)
        for z_val in np.unique(s.atoms.numbers):
            z_int = int(z_val)
            idx_z = np.flatnonzero(s.atoms.numbers == z_val)
            m_z = int(idx_z.size)
            if m_z <= 1:
                continue
            u_max_z = float(np.max(u_norms_all[idx_z]))
            if u_max_z <= 1e-12:
                continue
            rs_sub = rs_pos[idx_z]
            if 2.0 * u_max_z < 0.5 - 1e-6:
                ckey = (s.ref_id, z_int)
                is_clear = ref_clear_05_cache.get(ckey)
                if is_clear is None:
                    close_e, _ = find_periodic_neighbors(rs_sub, cell_arr, cutoff=0.5)
                    is_clear = close_e.shape[1] == 0
                    ref_clear_05_cache[ckey] = is_clear
                if is_clear:
                    continue
            s_sub = s_pos[idx_z]
            disp_pairs = minimum_image_displacement(
                np.repeat(s_sub, m_z, axis=0),
                np.tile(rs_sub, (m_z, 1)),
                cell_arr,
            )
            d2_mat = np.sum(disp_pairs * disp_pairs, axis=1).reshape(m_z, m_z)
            row_ind, col_ind = linear_sum_assignment(d2_mat)
            diag_cost = float(np.trace(d2_mat))
            opt_cost = float(d2_mat[row_ind, col_ind].sum())
            if not np.array_equal(col_ind, np.arange(m_z)) and opt_cost < diag_cost - 1e-8:
                raise ValueError(
                    f"Paired identical-species atom ordering mismatch between sample {s.sample_id!r} "
                    f"and ref_id={s.ref_id!r} for Z={z_int} (diagonal MIC sum d^2={diag_cost:.6f} A^2 "
                    f"vs optimal assignment {opt_cost:.6f} A^2)"
                )
        if (
            s.deform_density is not None
            and rs.deform_density is not None
            and s.deform_density.shape != rs.deform_density.shape
        ):
            raise ValueError(
                f"Paired FFT grid shape mismatch between sample {s.sample_id!r} "
                f"{tuple(s.deform_density.shape)} and ref_id={s.ref_id!r} {tuple(rs.deform_density.shape)}"
            )
        if (
            s.deform_density is not None
            and rs.deform_density is not None
            and s.nelect is not None
            and rs.nelect is not None
            and abs(float(s.nelect) - float(rs.nelect)) > 1e-3
        ):
            raise ValueError(
                f"Paired valence electron count mismatch between sample {s.sample_id!r} "
                f"(nelect={s.nelect}) and ref_id={s.ref_id!r} (nelect={rs.nelect})"
            )


@dataclass
class EPCTrainConfig:
    """Training controls for partial labels and optional susceptibility regularization.

    Set sadl_weight > 0 to add the scalar deficit and, on paired samples, the
    polar deficit. With sadl_demand=None the endpoint sets demand. The scalar
    history holds up to sadl_buffer_frames previous detached training frames.

    At two_pass_paired_atoms or more atoms, step_sample differentiates one
    endpoint at a time at fixed weights. Set it to zero to keep both live.
    """

    epochs: int = 30
    probes_per_step: int = 1024
    importance_fraction: float = 0.5
    bridge_lr: float = 1e-4
    decoder_lr: float = 2e-5
    epc_lr: float = 2e-4
    backbone_lr: float = 1e-5
    anchor_weight: float = 1e-2
    energy_weight: float = 1.0
    force_weight: float = 10.0
    stress_weight: float = 2.0
    density_weight: float = 5.0
    delta_density_weight: float = 10.0
    delta_force_weight: float = 10.0
    dos_weight: float = 0.2
    flow_straight_weight: float = 0.05
    flow_ke_weight: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42
    select_metric: str = "force"  # "force" (consistent across ablation arms), "joint", or "loss"
    sadl_weight: float = 0.0
    sadl_gamma: float = 9.0
    sadl_ridge: float = 1e-3
    sadl_demand: float | None = None
    sadl_buffer_frames: int = 8
    two_pass_paired_atoms: int = 24


def load_samples_from_manifest(
    manifest_path: str | Path,
    *,
    trust_deform_npz: bool = False,
) -> list[HydrideSample]:
    """Load an asymmetric hydride / multi-domain EPC dataset from a JSON manifest.

    Manifest format (list of dicts):
      [
        {
          "id": "LaH10_200GPa_eq",
          "outcar": "runs/eq/OUTCAR",          # or "poscar" + explicit energy/forces/stress
          "chgcar": "runs/eq/CHGCAR.gz",       # optional
          "potcar": "runs/POTCAR",             # required if chgcar is given (e.g. La + H_h)
          "doscar": "runs/eq/DOSCAR",          # optional
          "split": "train"
        },
        {
          "id": "LaH10_200GPa_phonon_mode12",
          "outcar": "runs/ph12/OUTCAR",
          "chgcar": "runs/ph12/CHGCAR.gz",
          "potcar": "runs/POTCAR",
          "ref_id": "LaH10_200GPa_eq",         # enables paired Delta_rho & Delta_F loss!
          "split": "train"
        }
      ]
    """
    mpath = Path(manifest_path)
    base_dir = mpath.parent
    entries = json.loads(mpath.read_text(encoding="utf-8"))
    samples: list[HydrideSample] = []

    # Pre-count trajectory file references so packed multi-frame `.extxyz` shards
    # referenced by many single-frame entries are parsed once in O(N) rather than O(N^2).
    traj_ref_counts: dict[tuple[str, bool], int] = {}
    for item in entries:
        t_rel = item.get("outcar") or item.get("vasprun")
        f_str = str(item.get("frame", "-1")).strip()
        if t_rel and f_str.lstrip("+-").isdigit():
            t_key = (
                str((base_dir / t_rel).resolve()),
                bool(item.get("force_consistent_energy", True)),
            )
            traj_ref_counts[t_key] = traj_ref_counts.get(t_key, 0) + 1
    shared_traj_cache: dict[tuple[str, bool], list[dict[str, object]]] = {}

    for idx, item in enumerate(entries):
        sid = str(item.get("id", f"sample_{idx:04d}"))
        split = str(item.get("split", "train"))
        ref_id = item.get("ref_id")
        include_energy = bool(item.get("include_energy", True))
        include_stress = bool(item.get("include_stress", True))

        atoms: Atoms | None = None
        energy = item.get("energy")
        forces = (
            np.asarray(item["forces"], dtype=np.float32)
            if item.get("forces") is not None
            else None
        )
        stress = (
            np.asarray(item["stress"], dtype=np.float32)
            if item.get("stress") is not None
            else None
        )

        if item.get("outcar") or item.get("vasprun"):
            tpath = base_dir / (item.get("outcar") or item.get("vasprun"))
            frame_idx = str(item.get("frame", "-1")).strip()
            force_consistent = bool(item.get("force_consistent_energy", True))
            t_key = (str(tpath.resolve()), force_consistent)
            if frame_idx.lstrip("+-").isdigit() and traj_ref_counts.get(t_key, 0) > 1:
                all_frs = shared_traj_cache.get(t_key)
                if all_frs is None:
                    all_frs = read_vasp_trajectory_frames(
                        tpath, index=":", force_consistent_energy=force_consistent
                    )
                    shared_traj_cache[t_key] = all_frs
                f_int = int(frame_idx)
                try:
                    frames = [all_frs[f_int]]
                except IndexError as exc:
                    raise ValueError(
                        f"Sample {sid!r}: frame={frame_idx!r} out of range for {tpath} ({len(all_frs)} frames)"
                    ) from exc
            else:
                frames = read_vasp_trajectory_frames(
                    tpath, index=frame_idx, force_consistent_energy=force_consistent
                )
            if not frames:
                raise ValueError(
                    f"Sample {sid!r}: zero trajectory frames parsed from {tpath} (frame={frame_idx!r})"
                )
            if len(frames) == 1:
                fr = frames[0]
                atoms = fr["atoms"]
                if energy is None:
                    energy = fr["energy"]
                if forces is None:
                    forces = fr["forces"]
                if stress is None:
                    stress = fr["stress"]
            else:
                single_only_keys = [
                    k
                    for k in (
                        "chgcar",
                        "deform_npz",
                        "doscar",
                        "dos_ef",
                        "structure",
                        "energy",
                        "forces",
                        "stress",
                        "d3_energy_eV",
                        "d3_forces_eV_A",
                    )
                    if item.get(k) is not None
                ]
                if single_only_keys:
                    raise ValueError(
                        f"Sample {sid!r}: multi-frame trajectory ({len(frames)} frames) cannot attach "
                        f"single-structure field(s) {single_only_keys}"
                    )
                for f_i, fr in enumerate(frames):
                    samples.append(
                        HydrideSample(
                            sample_id=f"{sid}_f{f_i:04d}",
                            atoms=fr["atoms"],
                            energy=fr["energy"] if include_energy else None,
                            forces=fr["forces"],
                            stress=fr["stress"] if include_stress else None,
                            nelect=float(item["nelect"]) if item.get("nelect") is not None else float(len(fr["atoms"])),
                            ref_id=ref_id,
                            split=split,
                        )
                    )
                continue

        if item.get("structure"):
            struct_atoms = ase_read(str(base_dir / item["structure"]))
            if atoms is None:
                atoms = struct_atoms
            else:
                assert_structures_compatible(atoms, struct_atoms, sample_id=sid)

        deform_rho = None
        nelect = item.get("nelect")
        if item.get("chgcar"):
            cpath = base_dir / item["chgcar"]
            if item.get("potcar"):
                chg_atoms, total_rho = read_chgcar(cpath)
                if atoms is None:
                    atoms = chg_atoms
                else:
                    assert_structures_compatible(atoms, chg_atoms, sample_id=sid)
                sad_rho, pot_nelect = compute_sad_from_potcar(
                    chg_atoms, total_rho.shape, base_dir / item["potcar"]
                )
                deform_rho = (total_rho - sad_rho).astype(np.float32)
                if nelect is None:
                    nelect = pot_nelect
            elif item.get("deform_npz"):
                with np.load(base_dir / item["deform_npz"]) as npz_data:
                    deform_rho = npz_data["deformation_density"].astype(np.float32)
                    if nelect is None and "nelect" in npz_data:
                        nelect = float(np.asarray(npz_data["nelect"]).item())
                if (
                    deform_rho.ndim != 3
                    or any(s <= 0 for s in deform_rho.shape)
                    or not np.isfinite(deform_rho).all()
                ):
                    raise ValueError(
                        f"Sample {sid!r}: deform_npz must contain a finite 3D 'deformation_density' array, "
                        f"got shape={deform_rho.shape}"
                    )
                if trust_deform_npz and nelect is not None:
                    ne_val = float(nelect)
                    if not math.isfinite(ne_val) or ne_val <= 0.0:
                        raise ValueError(
                            f"Sample {sid!r}: invalid explicit nelect={nelect!r}; expected finite > 0"
                        )
                    chg_atoms, chg_shape = read_chgcar_header(cpath)
                    if atoms is None:
                        atoms = chg_atoms
                    else:
                        assert_structures_compatible(atoms, chg_atoms, sample_id=sid)
                    if deform_rho.shape != chg_shape:
                        raise ValueError(
                            f"Sample {sid!r}: deform_npz shape {deform_rho.shape} != CHGCAR shape {chg_shape}"
                        )
                    nelect = ne_val
                else:
                    chg_atoms, total_rho = read_chgcar(cpath)
                    if atoms is None:
                        atoms = chg_atoms
                    else:
                        assert_structures_compatible(atoms, chg_atoms, sample_id=sid)
                    if deform_rho.shape != total_rho.shape:
                        raise ValueError(
                            f"Sample {sid!r}: deform_npz shape {deform_rho.shape} != CHGCAR shape {total_rho.shape}"
                        )
                    chg_vol = abs(float(np.linalg.det(chg_atoms.cell.array)))
                    chg_nelect = chg_vol * float(np.mean(total_rho, dtype=np.float64))
                    if nelect is None:
                        if not math.isfinite(chg_nelect) or chg_nelect <= 1e-3:
                            raise ValueError(
                                f"Sample {sid!r}: 'chgcar' + 'deform_npz' omitted 'nelect', and CHGCAR "
                                f"integrated valence electron count ({chg_nelect:.6f}) is not positive; "
                                "specify 'nelect' explicitly in the manifest."
                            )
                        nelect = chg_nelect
                    else:
                        ne_val = float(nelect)
                        if not math.isfinite(ne_val) or ne_val <= 0.0:
                            raise ValueError(
                                f"Sample {sid!r}: invalid explicit nelect={nelect!r}; expected finite > 0"
                            )
                        if (
                            math.isfinite(chg_nelect)
                            and chg_nelect > 1e-3
                            and abs(ne_val - chg_nelect) > max(0.25, 0.05 * ne_val)
                        ):
                            raise ValueError(
                                f"Sample {sid!r}: explicit nelect={ne_val:.6f} disagrees with CHGCAR "
                                f"integrated valence electrons ({chg_nelect:.6f})"
                            )
            else:
                raise ValueError(
                    f"Sample {sid} specifies 'chgcar' without 'potcar' (needed for hard-PAW SAD)"
                )
        elif item.get("deform_npz"):
            with np.load(base_dir / item["deform_npz"]) as npz_data:
                deform_rho = npz_data["deformation_density"].astype(np.float32)
                if nelect is None and "nelect" in npz_data:
                    nelect = float(np.asarray(npz_data["nelect"]).item())
            if (
                deform_rho.ndim != 3
                or any(s <= 0 for s in deform_rho.shape)
                or not np.isfinite(deform_rho).all()
            ):
                raise ValueError(
                    f"Sample {sid!r}: standalone deform_npz must contain a finite 3D 'deformation_density' array, "
                    f"got shape={deform_rho.shape}"
                )
            if nelect is None:
                raise ValueError(
                    f"Sample {sid!r}: standalone 'deform_npz' without 'chgcar' requires explicit 'nelect' "
                    "(in manifest item or inside deform_npz['nelect'])."
                )
            ne_val = float(nelect)
            if not math.isfinite(ne_val) or ne_val <= 0.0:
                raise ValueError(
                    f"Sample {sid!r}: invalid nelect={nelect!r} for standalone 'deform_npz'; expected finite > 0"
                )
            nelect = ne_val

        if atoms is None:
            raise ValueError(f"Sample {sid} did not provide any structure source")

        if item.get("d3_energy_eV") is not None and energy is not None:
            energy = float(energy) - float(item["d3_energy_eV"])
        if item.get("d3_forces_eV_A") is not None and forces is not None:
            d3_f = np.asarray(item["d3_forces_eV_A"], dtype=np.float32)
            if d3_f.shape != forces.shape:
                raise ValueError(
                    f"Sample {sid!r}: d3_forces_eV_A shape {d3_f.shape} != forces shape {forces.shape}"
                )
            forces = (forces - d3_f).astype(np.float32)
        if not include_energy:
            energy = None
        if not include_stress:
            stress = None

        dos_ef = item.get("dos_ef")
        if dos_ef is None and item.get("doscar"):
            dos_ef = read_doscar_fermi_dos(base_dir / item["doscar"])

        samples.append(
            HydrideSample(
                sample_id=sid,
                atoms=atoms,
                energy=float(energy) if energy is not None else None,
                forces=forces,
                stress=stress,
                deform_density=deform_rho,
                nelect=float(nelect) if nelect is not None else float(len(atoms)),
                dos_ef=float(dos_ef) if dos_ef is not None else None,
                ref_id=ref_id,
                split=split,
            )
        )

    return samples


class _PreparedSample:
    """Precomputed crystal graph, ProbeMesh, and memory-frugal exact Horvitz-Thompson voxel sampler.

    Uses zero-copy contiguous `float32` `flat_deform` plus a 2-level `float64` block cumulative-sum tree
    (`_BLOCK_SIZE = 4096`) instead of materializing a full-grid `float64` probability array and per-step
    `O(N)` cumulative sum. For 288-atom `(24,24)` NbSe2 `640x640x60` (`24.58M` voxels) CHGCARs, this cuts
    resident RAM per frame by ~4x (`393 MB -> 98 MB`) and speeds up per-step sampling by ~300x while
    preserving the exact unbiased `1 / (N * q_mix[i])` Horvitz-Thompson importance estimator.
    """

    _BLOCK_SIZE: int = 4096

    def __init__(
        self,
        raw: HydrideSample,
        cutoff: float,
        device: torch.device,
        dtype: torch.dtype,
        *,
        probe_cutoff: float | None = None,
    ):
        self.raw = raw
        self._cutoff = float(cutoff if probe_cutoff is None else probe_cutoff)
        self._probe_dtype = np.float64 if probe_cutoff is not None and dtype == torch.float64 else np.float32
        self.graph: DifferentiableCrystalGraph = build_crystal_graph(
            raw.atoms, cutoff=cutoff, device=device, dtype=dtype
        )
        self._mesh: ProbeMesh | None = None
        self.flat_deform: np.ndarray | None = None
        self._block_cdf: np.ndarray | None = None
        self._abs_sum: float = 0.0
        self.grid_shape: tuple[int, int, int] | None = None
        self.has_density: bool = raw.deform_density is not None

        if raw.deform_density is not None:
            self.grid_shape = tuple(int(s) for s in raw.deform_density.shape)
            if (
                isinstance(raw.deform_density, np.ndarray)
                and raw.deform_density.dtype == np.float32
                and raw.deform_density.flags.c_contiguous
            ):
                self.flat_deform = raw.deform_density.ravel()
            else:
                self.flat_deform = np.ascontiguousarray(
                    raw.deform_density, dtype=np.float32
                ).ravel()

            n_tot = int(self.flat_deform.size)
            bs = self._BLOCK_SIZE
            n_blocks = (n_tot + bs - 1) // bs
            block_sums = np.empty(n_blocks, dtype=np.float64)
            for b_i in range(n_blocks):
                sl = self.flat_deform[b_i * bs : min((b_i + 1) * bs, n_tot)]
                block_sums[b_i] = float(np.abs(sl, dtype=np.float32).sum(dtype=np.float64)) + 1e-6 * sl.size
            self._block_cdf = np.cumsum(block_sums, dtype=np.float64)
            self._abs_sum = float(self._block_cdf[-1])

    @property
    def mesh(self) -> ProbeMesh | None:
        """Lazily construct and cache `ProbeMesh` only when voxel probes are queried."""
        if self.grid_shape is None:
            return None
        if self._mesh is None:
            self._mesh = ProbeMesh(
                self.raw.atoms, shape=self.grid_shape, cutoff=self._cutoff
            )
        return self._mesh

    def graph_on(
        self, device: torch.device, dtype: torch.dtype
    ) -> DifferentiableCrystalGraph:
        """Return crystal graph on `(device, dtype)`, streaming from CPU on demand."""
        if self.graph.pos.device == device and self.graph.pos.dtype == dtype:
            return self.graph
        return self.graph.to(device=device, dtype=dtype)

    @property
    def imp_probs(self) -> np.ndarray | None:
        """On-demand normalized importance distribution (kept for backward compatibility)."""
        if self.flat_deform is None:
            return None
        abs_d = np.abs(self.flat_deform).astype(np.float64) + 1e-6
        return abs_d / self._abs_sum

    def _prob_at(self, idx: np.ndarray) -> np.ndarray:
        assert self.flat_deform is not None
        return (np.abs(self.flat_deform[idx]).astype(np.float64) + 1e-6) / self._abs_sum

    def _draw_from_self_imp(self, m: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `m` indices with replacement from `(abs(flat_deform) + 1e-6) / _abs_sum` in O(m log B)."""
        assert self.flat_deform is not None and self._block_cdf is not None
        if m <= 0:
            return np.empty(0, dtype=np.int64)
        n_tot = int(self.flat_deform.size)
        bs = self._BLOCK_SIZE
        u = rng.random(m) * self._abs_sum
        blk_idx = np.searchsorted(self._block_cdf, u, side="right")
        blk_idx = np.clip(blk_idx, 0, len(self._block_cdf) - 1)
        out = np.empty(m, dtype=np.int64)
        for j in range(m):
            b = int(blk_idx[j])
            prev = 0.0 if b == 0 else float(self._block_cdf[b - 1])
            rem = float(u[j]) - prev
            start = b * bs
            stop = min(start + bs, n_tot)
            local_w = np.abs(self.flat_deform[start:stop]).astype(np.float64) + 1e-6
            local_cdf = np.cumsum(local_w)
            off = int(np.searchsorted(local_cdf, rem, side="right"))
            if off >= stop - start:
                off = stop - start - 1
            out[j] = start + off
        return out

    def sample_voxels(
        self,
        n_probes: int,
        imp_frac: float,
        rng: np.random.Generator,
        device: torch.device,
        dtype: torch.dtype,
        custom_imp_probs: np.ndarray | None = None,
        paired_ref: "_PreparedSample | None" = None,
    ) -> tuple[
        np.ndarray,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Draw uniform or |Delta_rho|-importance voxels with exact unbiased importance weights."""
        assert self.mesh is not None and self.flat_deform is not None
        n_tot = int(self.flat_deform.size)
        k = min(int(n_probes), n_tot)

        if imp_frac <= 0.0:
            idx = rng.choice(n_tot, size=k, replace=False)
            weights = np.ones(k, dtype=np.float32)
        elif custom_imp_probs is not None:
            imp_eff = min(float(imp_frac), 0.95)
            q_mix = (1.0 - imp_eff) * (1.0 / n_tot) + imp_eff * custom_imp_probs
            q_mix = q_mix / q_mix.sum()
            idx = rng.choice(n_tot, size=k, replace=True, p=q_mix)
            weights = (1.0 / (n_tot * q_mix[idx])).astype(np.float32)
        else:
            # Exact mixture sampling without O(N) array allocation:
            # q_mix[i] = (1 - imp_eff)/N + imp_eff * p_base[i]
            imp_eff = min(float(imp_frac), 0.95)
            coin_imp = rng.random(k) < imp_eff
            idx = np.empty(k, dtype=np.int64)
            n_unif = int(np.sum(~coin_imp))
            if n_unif > 0:
                idx[~coin_imp] = rng.integers(0, n_tot, size=n_unif, dtype=np.int64)
            n_imp = k - n_unif
            if n_imp > 0:
                if paired_ref is not None and paired_ref.flat_deform is not None:
                    coin_ref = rng.random(n_imp) < 0.5
                    n_ref = int(np.sum(coin_ref))
                    n_self = n_imp - n_ref
                    imp_draws = np.empty(n_imp, dtype=np.int64)
                    if n_self > 0:
                        imp_draws[~coin_ref] = self._draw_from_self_imp(n_self, rng)
                    if n_ref > 0:
                        imp_draws[coin_ref] = paired_ref._draw_from_self_imp(n_ref, rng)
                    idx[coin_imp] = imp_draws
                else:
                    idx[coin_imp] = self._draw_from_self_imp(n_imp, rng)

            if paired_ref is not None and paired_ref.flat_deform is not None:
                p_base = 0.5 * (self._prob_at(idx) + paired_ref._prob_at(idx))
            else:
                p_base = self._prob_at(idx)
            q_idx = (1.0 - imp_eff) * (1.0 / n_tot) + imp_eff * p_base
            weights = (1.0 / (n_tot * q_idx)).astype(np.float32)

        pts, sites, vec_cyc = self.mesh.query_flat_indices(idx, dtype=self._probe_dtype)
        probe_tuple = (
            torch.as_tensor(pts, dtype=torch.long, device=device),
            torch.as_tensor(sites, dtype=torch.long, device=device),
            torch.as_tensor(vec_cyc, dtype=dtype, device=device),
            k,
        )
        targets = torch.as_tensor(self.flat_deform[idx], dtype=dtype, device=device)
        w_tensor = torch.as_tensor(weights, dtype=dtype, device=device)
        return idx, probe_tuple, targets, w_tensor

    def query_fixed_voxels(
        self, idx: np.ndarray, device: torch.device, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor]:
        assert self.mesh is not None and self.flat_deform is not None
        pts, sites, vec_cyc = self.mesh.query_flat_indices(idx, dtype=self._probe_dtype)
        probe_tuple = (
            torch.as_tensor(pts, dtype=torch.long, device=device),
            torch.as_tensor(sites, dtype=torch.long, device=device),
            torch.as_tensor(vec_cyc, dtype=dtype, device=device),
            len(idx),
        )
        targets = torch.as_tensor(self.flat_deform[idx], dtype=dtype, device=device)
        return probe_tuple, targets


def flow_trajectory_loss(
    h_1: torch.Tensor,
    flow_info: dict[str, Any],
    straight_weight: float = 0.05,
    ke_weight: float = 1e-3,
) -> torch.Tensor:
    velocities = flow_info.get("velocities", [])
    if not velocities:
        return h_1.new_zeros(())
    h_0 = flow_info["h_0"]
    scale = flow_info["scale"]
    disp = ((h_1 - h_0) / scale).detach()

    s_sum = h_1.new_zeros(())
    k_sum = h_1.new_zeros(())
    for v in velocities:
        vn = v / scale
        s_sum = s_sum + (vn - disp).square().mean()
        k_sum = k_sum + vn.square().mean()
    n = float(len(velocities))
    return straight_weight * (s_sum / n) + ke_weight * (k_sum / n)


@contextmanager
def paired_reference_eval(model: torch.nn.Module):
    """Evaluate a deterministic reference with first-order geometry gradients only.

    PxDSCFModel.train() keeps the frozen trial model in eval mode. Trainable
    endpoints must also give the same values when replayed in training mode.
    """
    for module in model.modules():
        if module.training and (
            isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
            or (isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p)
        ):
            raise ValueError(
                "Two-pass paired training requires deterministic endpoints. "
                "Disable dropout/batch normalization or set two_pass_paired_atoms=0."
            )
    was_training = model.training
    try:
        model.eval()
        with torch.enable_grad():
            yield
    finally:
        model.train(was_training)


def _detached_endpoint(out: dict[str, Any]) -> dict[str, torch.Tensor]:
    keys = ("forces", "probe_density", "h_1", "coeff", "dipoles_cart", "field_cart")
    return {k: out[k].detach() for k in keys if k in out}


_Probes = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]


@dataclass
class _SampleInputs:
    """Graph-free probes and targets shared by both partial derivatives."""

    primary: _PreparedSample
    reference: _PreparedSample | None = None
    probes: _Probes | None = None
    ref_probes: _Probes | None = None
    rho_target: torch.Tensor | None = None
    rho_weights: torch.Tensor | None = None
    delta_charge: torch.Tensor | None = None
    delta_forces: torch.Tensor | None = None
    displacement: torch.Tensor | None = None
    paired_force: bool = False


class AsymmetricEPCTrainer:
    """Trains PxD-EPC jointly on forces, energies, stresses, densities, and phonon responses."""

    def __init__(
        self,
        model: PxDEPCModel,
        samples: list[HydrideSample],
        config: EPCTrainConfig | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.model = model
        self.cfg = config or EPCTrainConfig()
        if self.cfg.select_metric not in ("force", "joint", "loss"):
            raise ValueError(
                f"Invalid select_metric={self.cfg.select_metric!r}; expected 'force', 'joint', or 'loss'"
            )
        self.dtype = dtype
        self.dev = model.dev
        if not 0 <= self.cfg.sadl_weight < math.inf:
            raise ValueError("sadl_weight must be finite and nonnegative")
        self.sadl = self._make_sadl() if self.cfg.sadl_weight > 0 else None
        # Decouple epoch-order shuffling RNG from voxel-probe sampling RNG and validation RNG
        # so enabling/disabling CHGCAR density supervision NEVER alters training sample order!
        self.shuffle_rng = np.random.default_rng(self.cfg.seed)
        self.probe_rng = np.random.default_rng(self.cfg.seed + 104729)
        self.rng = self.probe_rng

        validate_samples_dataset(samples)

        self.prepared: dict[str, _PreparedSample] = {}
        self.train_ids: list[str] = []
        self.val_ids: list[str] = []
        self.test_ids: list[str] = []

        cpu_dev = torch.device("cpu")
        probe_cutoff = model.decoder.cutoff if isinstance(model.decoder, AnalyticalPhysicalBasisDecoder) else None
        for s in samples:
            prep = _PreparedSample(
                s, cutoff=model.config.cutoff, device=cpu_dev, dtype=dtype, probe_cutoff=probe_cutoff
            )
            self.prepared[s.sample_id] = prep
            if s.split == "train":
                self.train_ids.append(s.sample_id)
            elif s.split == "val":
                self.val_ids.append(s.sample_id)
            else:
                self.test_ids.append(s.sample_id)

        if not self.train_ids:
            raise ValueError("Dataset contains zero training samples")

        # Snapshot initial Bridge & Decoder weights for L2-SP anchor regularization.
        # Protect pretrained flow_refiner parameters when they were loaded from an upstream
        # checkpoint (P1.4); always exclude newly initialized ScreenedHartreeLayer weights.
        pretrained_bridge_keys = getattr(self.model, "_pretrained_bridge_keys", None)
        if pretrained_bridge_keys is None and hasattr(self.model, "base"):
            pretrained_bridge_keys = getattr(self.model.base, "_pretrained_bridge_keys", None)
        self.anchors: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        for name, p in self.model.bridge.named_parameters():
            if not p.requires_grad or "hartree" in name:
                continue
            if "flow_refiner" in name and (
                pretrained_bridge_keys is None or name not in pretrained_bridge_keys
            ):
                continue
            self.anchors.append((p, p.detach().clone()))
        for name, p in self.model.decoder.named_parameters():
            if p.requires_grad and "hartree" not in name:
                self.anchors.append((p, p.detach().clone()))

        raw_groups = [
            dict(params=[p for p in self.model.bridge.parameters() if p.requires_grad], lr=self.cfg.bridge_lr),
            dict(params=[p for p in self.model.decoder.parameters() if p.requires_grad], lr=self.cfg.decoder_lr),
            dict(params=[p for p in self.model.epc_head.parameters() if p.requires_grad], lr=self.cfg.epc_lr),
        ]
        scf_layer = getattr(self.model, "scf_layer", None)
        if scf_layer is not None:
            raw_groups.append(
                dict(params=[p for p in scf_layer.parameters() if p.requires_grad], lr=self.cfg.epc_lr)
            )
        for head_name in ("born_head", "eps_bg_head"):
            diel_head = getattr(self.model, head_name, None)
            if diel_head is not None:
                raw_groups.append(
                    dict(params=[p for p in diel_head.parameters() if p.requires_grad], lr=self.cfg.epc_lr)
                )
        if self.model.dos_head is not None:
            raw_groups.append(
                dict(params=[p for p in self.model.dos_head.parameters() if p.requires_grad], lr=self.cfg.epc_lr)
            )
        bb_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        if bb_params:
            raw_groups.append(dict(params=bb_params, lr=self.cfg.backbone_lr))

        param_groups = [g for g in raw_groups if g["params"]]
        if not param_groups:
            raise ValueError("AsymmetricEPCTrainer requires at least one trainable parameter (all requires_grad=False)")

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)
        total_steps = max(1, self.cfg.epochs * len(self.train_ids))
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-6
        )
        self._epoch_ref_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _make_sadl(self) -> SusceptibilitySADLLoss:
        return SusceptibilitySADLLoss(
            gamma=self.cfg.sadl_gamma, ridge=self.cfg.sadl_ridge,
            demand=self.cfg.sadl_demand, buffer_frames=self.cfg.sadl_buffer_frames,
        )

    @staticmethod
    def _scf_metrics(out: dict[str, Any]) -> dict[str, float]:
        """Report each primary frame once, independent of paired-reference reuse."""
        if "scf_iters" not in out:
            return {}
        return dict(
            scf_iters=float(out["scf_iters"]),
            scf_res=float(out["scf_residual_rms"]),
            scf_eV=float(out["energy_scf_relax"].detach()),
            scf_converged=float(out["scf_converged"]),
        )

    def _displacement(self, raw: HydrideSample, ref: HydrideSample) -> torch.Tensor:
        u = minimum_image_displacement(raw.atoms.positions, ref.atoms.positions, raw.atoms.cell.array)
        return torch.as_tensor(u, dtype=self.dtype, device=self.dev)

    def _delta_forces(self, raw: HydrideSample, ref: HydrideSample) -> torch.Tensor | None:
        # Never mix a prediction on one side with a label on the other.
        if raw.forces is None or ref.forces is None:
            return None
        return torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev) - torch.as_tensor(
            ref.forces, dtype=self.dtype, device=self.dev
        )

    def refresh_reference_cache(self):
        """Clear legacy reference cache (paired references are now evaluated live at current parameters)."""
        self._epoch_ref_cache.clear()

    def _l2sp_loss(self) -> torch.Tensor:
        if not self.anchors or self.cfg.anchor_weight <= 0.0:
            return torch.zeros((), dtype=self.dtype, device=self.dev)
        acc = torch.zeros((), dtype=self.dtype, device=self.dev)
        for p, p0 in self.anchors:
            acc = acc + (p - p0).square().mean()
        return self.cfg.anchor_weight * (acc / len(self.anchors))

    def _sample_inputs(self, prep: _PreparedSample) -> _SampleInputs:
        raw = prep.raw
        ref = self.prepared.get(raw.ref_id)
        batch = _SampleInputs(prep)
        paired_rho = (
            ref is not None and prep.has_density and ref.has_density
            and ref.grid_shape == prep.grid_shape and self.cfg.delta_density_weight > 0.0
        )
        if prep.has_density:
            idx, batch.probes, batch.rho_target, batch.rho_weights = prep.sample_voxels(
                n_probes=self.cfg.probes_per_step,
                imp_frac=self.cfg.importance_fraction,
                rng=self.rng,
                device=self.dev,
                dtype=self.dtype,
                paired_ref=ref if paired_rho else None,
            )
            if paired_rho:
                batch.ref_probes, ref_rho = ref.query_fixed_voxels(idx, device=self.dev, dtype=self.dtype)
                batch.delta_charge = raw.volume * batch.rho_target - ref.raw.volume * ref_rho

        if ref is not None:
            if self.sadl is not None or self.cfg.delta_force_weight > 0.0:
                batch.delta_forces = self._delta_forces(raw, ref.raw)
            batch.paired_force = batch.delta_forces is not None and self.cfg.delta_force_weight > 0.0
            if self.sadl is not None:
                batch.displacement = self._displacement(raw, ref.raw)
            if paired_rho or batch.paired_force or batch.displacement is not None:
                batch.reference = ref
        return batch

    def _forward_reference(self, batch: _SampleInputs) -> dict[str, Any]:
        assert batch.reference is not None
        return self.model.forward_graph(
            batch.reference.graph_on(self.dev, self.dtype),
            compute_forces=batch.paired_force,
            compute_stress=False,
            probe_tuple=batch.ref_probes,
        )

    def _primary_loss(
        self, batch: _SampleInputs, out: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raw = batch.primary.raw
        rho_target, rho_weights = batch.rho_target, batch.rho_weights
        loss = self._l2sp_loss()
        if any(p.requires_grad for p in self.model.bridge.parameters()):
            loss = loss + flow_trajectory_loss(
                out["h_1"],
                out["flow_info"],
                straight_weight=self.cfg.flow_straight_weight,
                ke_weight=self.cfg.flow_ke_weight,
            )
        metrics: dict[str, float] = dict(
            q_rms=float(out["charges"].detach().square().mean().sqrt().item()),
            p_rms=float(out["dipoles_cart"].detach().square().mean().sqrt().item()),
            screen_eV=float(out["energy_screen"].detach().item()),
        )
        metrics.update(self._scf_metrics(out))

        n_atoms = len(raw.atoms)
        if raw.energy is not None:
            e_tgt = torch.tensor(raw.energy, dtype=self.dtype, device=self.dev)
            l_e = F.smooth_l1_loss(out["energy"] / n_atoms, e_tgt / n_atoms, beta=0.02)
            loss = loss + self.cfg.energy_weight * l_e
            metrics["energy_mae_per_atom"] = float(
                (out["energy"].detach() - e_tgt).abs().item() / n_atoms
            )

        if raw.forces is not None:
            f_tgt = torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
            l_f = F.smooth_l1_loss(out["forces"], f_tgt, beta=0.05)
            loss = loss + self.cfg.force_weight * l_f
            metrics["force_mae"] = float((out["forces"].detach() - f_tgt).abs().mean().item())

        if raw.stress is not None:
            s_tgt = torch.as_tensor(raw.stress, dtype=self.dtype, device=self.dev)
            l_s = F.smooth_l1_loss(out["stress"], s_tgt, beta=0.01)
            loss = loss + self.cfg.stress_weight * l_s
            metrics["stress_mae"] = float((out["stress"].detach() - s_tgt).abs().mean().item())

        if rho_target is not None and rho_weights is not None:
            nelect = max(float(raw.nelect or n_atoms), 1.0)
            vol = raw.volume
            err = (out["probe_density"] - rho_target).abs()
            l_rho = (rho_weights * err).mean() * (vol / nelect)
            loss = loss + self.cfg.density_weight * l_rho
            metrics["density_pct"] = float(100.0 * l_rho.detach().item())

        if raw.dos_ef is not None and "dos_ef" in out:
            d_tgt = torch.tensor(raw.dos_ef, dtype=self.dtype, device=self.dev)
            l_dos = F.smooth_l1_loss(out["dos_ef"] / n_atoms, d_tgt / n_atoms, beta=0.05)
            loss = loss + self.cfg.dos_weight * l_dos
            d_abs = float((out["dos_ef"].detach() - d_tgt).abs().item())
            metrics["dos_mae"] = d_abs
            metrics["dos_mae_per_atom"] = d_abs / n_atoms

        return loss, metrics

    def _sample_loss(
        self,
        batch: _SampleInputs,
        out: dict[str, Any],
        ref_out: dict[str, Any] | None,
        *,
        reference_only: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Share the paired objective, reporting metrics and updating history only once."""
        raw = batch.primary.raw
        if reference_only:
            loss = torch.zeros((), dtype=self.dtype, device=self.dev)
            metrics = {}
        else:
            loss, metrics = self._primary_loss(batch, out)

        if batch.delta_charge is not None:
            nelect = max(float(raw.nelect or len(raw.atoms)), 1.0)
            dq_pred = (
                raw.volume * out["probe_density"]
                - batch.reference.raw.volume * ref_out["probe_density"]
            )
            l_drho = (batch.rho_weights * (dq_pred - batch.delta_charge).abs()).mean() / nelect
            loss = loss + self.cfg.delta_density_weight * l_drho
            if not reference_only:
                metrics["delta_density_pct"] = float(100.0 * l_drho.detach().item())

        if batch.paired_force:
            df_pred = out["forces"] - ref_out["forces"]
            l_df = F.smooth_l1_loss(df_pred, batch.delta_forces, beta=0.02)
            loss = loss + self.cfg.delta_force_weight * l_df
            if not reference_only:
                metrics["delta_force_mae"] = float((df_pred.detach() - batch.delta_forces).abs().mean())

        if self.sadl is not None:
            branches: dict[str, dict[str, float]] = {}
            penalty: torch.Tensor | None = None
            # Only labeled primary frames may enter the rolling scalar history.
            if not reference_only and raw.forces is not None:
                forces = torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
                invariant = extract_invariant_electronic_features(out), forces.norm(dim=1, keepdim=True)
                if raw.split == "train":
                    inv_loss, branches["invariant"] = self.sadl.invariant(*invariant)
                else:
                    inv_loss, branches["invariant"] = self.sadl(*invariant)
                penalty = inv_loss
            if batch.displacement is not None:
                polar = extract_polar_susceptibility_features(
                    out, ref_out, batch.displacement, delta_forces=batch.delta_forces,
                )
                polar_loss, branches["polar"] = self.sadl(*polar, center=False)
                penalty = polar_loss if penalty is None else (penalty + polar_loss)
            if penalty is not None:
                loss = loss + self.cfg.sadl_weight * penalty
            if penalty is not None and not reference_only:
                metrics["sadl_loss"] = float(penalty.detach())
                for key in ("k_exc", "k_tr", "q"):
                    for name, values in branches.items():
                        metrics[f"sadl_{name}_{key}"] = values[key]
                    metrics[f"sadl_{key}"] = sum(b[key] for b in branches.values()) / len(branches)

        return loss, metrics

    def _forward_primary(self, batch: _SampleInputs) -> dict[str, Any]:
        prep = batch.primary
        return self.model.forward_graph(
            prep.graph_on(self.dev, self.dtype),
            compute_forces=prep.raw.forces is not None,
            compute_stress=prep.raw.stress is not None,
            probe_tuple=batch.probes,
        )

    def compute_sample_loss(self, sid: str) -> tuple[torch.Tensor, dict[str, float]]:
        """Return a differentiable loss with all supervised endpoints live."""
        self.model.train()
        batch = self._sample_inputs(self.prepared[sid])
        out = self._forward_primary(batch)
        ref_out = self._forward_reference(batch) if batch.reference is not None else None
        return self._sample_loss(batch, out, ref_out)

    def step_sample(
        self, sid: str, *, backward_inputs: tuple[torch.Tensor, ...] | None = None
    ) -> dict[str, float]:
        """Optionally restrict backpropagation to the fitted parameters of a frozen-trunk model."""
        if sid not in self.prepared:
            raise KeyError(f"Unknown sample_id {sid!r}")
        prep = self.prepared[sid]
        split = prep.raw.split
        if split != "train":
            raise ValueError(
                f"Refusing optimizer step on non-train sample {sid!r} (split={split!r})."
            )
        two_pass = (
            prep.raw.ref_id is not None
            and 0 < self.cfg.two_pass_paired_atoms <= len(prep.raw.atoms)
        )
        if two_pass:
            self.model.train()
            batch = self._sample_inputs(prep)
            ref_det = None
            if batch.reference is not None:
                with paired_reference_eval(self.model):
                    ref_det = _detached_endpoint(self._forward_reference(batch))
            out = self._forward_primary(batch)
            loss, metrics = self._sample_loss(batch, out, ref_det)
        else:
            loss, metrics = self.compute_sample_loss(sid)
        if not loss.requires_grad:
            raise RuntimeError(
                f"Sample {sid!r} produced a loss without trainable gradients (check supervision labels and frozen modules)"
            )
        loss_val = float(loss.detach().item())
        if not math.isfinite(loss_val):
            raise RuntimeError(
                f"Sample {sid!r} produced a non-finite loss ({loss_val}); aborting backward pass."
            )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward(inputs=backward_inputs)
        if two_pass and batch.reference is not None:
            # dL/dtheta is the sum of the two endpoint partials at fixed
            # weights. Release every live primary output before replaying R0.
            primary_det = _detached_endpoint(out)
            del out, loss, ref_det
            ref_out = self._forward_reference(batch)
            loss_b, _ = self._sample_loss(batch, primary_det, ref_out, reference_only=True)
            if not torch.isfinite(loss_b):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Sample {sid!r} produced a non-finite reference loss.")
            if loss_b.requires_grad:
                loss_b.backward(inputs=backward_inputs)
            del ref_out, loss_b

        for p_name, p in self.model.named_parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Non-finite gradient detected in parameter {p_name!r} on sample {sid!r}; "
                    "aborting optimizer step before parameter update."
                )
        if self.cfg.grad_clip > 0.0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip
            )
            if not bool(torch.isfinite(grad_norm).all().item()):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Non-finite total gradient norm ({float(grad_norm.item())}) on sample {sid!r}; "
                    "aborting optimizer step."
                )
        self.optimizer.step()
        self.scheduler.step()

        metrics["loss"] = loss_val
        return metrics

    @torch.no_grad()
    def diagnose_supply_demand(self, split: str = "val") -> dict[str, dict[str, float]]:
        """Pool scalar sites over the split and average polar scores over pairs.

        Available even with training SADL disabled. An absent branch returns
        an empty dictionary. Does not sample probes or read/update history.
        """
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Unknown split {split!r}, expected one of {ALLOWED_SPLITS}")
        sadl = self.sadl if self.sadl is not None else self._make_sadl()
        result: dict[str, dict[str, float]] = {"invariant": {}, "polar": {}}

        def diagnose(h: torch.Tensor, z: torch.Tensor, center: bool) -> dict[str, float]:
            _, stats = sadl(h, z, center=center)
            diag = representation_diagnostics(h, center=center)
            # Averaging Cartesian components as if they were independent
            # sites would make mean_norm and offdiag_cos axis-dependent.
            keys = diag.keys() if center else ("f_var", "erank")
            stats.update({key: float(diag[key]) for key in keys})
            return stats

        sites, pairs = [], []
        modes = {m: m.training for m in self.model.modules()}
        try:
            self.model.eval()
            for sid in getattr(self, f"{split}_ids"):
                prep = self.prepared[sid]
                raw = prep.raw
                ref = self.prepared.get(raw.ref_id)
                ref_raw = ref.raw if ref is not None else None
                need_df = ref is not None and (raw.forces is None or ref_raw.forces is None)
                out = self.model.forward_graph(
                    prep.graph_on(self.dev, self.dtype),
                    compute_forces=raw.forces is None or need_df,
                )
                ref_out = None
                if ref is not None:
                    ref_out = self.model.forward_graph(
                        ref.graph_on(self.dev, self.dtype), compute_forces=need_df,
                    )
                forces = (
                    torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
                    if raw.forces is not None else out["forces"].detach()
                )
                sites.append((extract_invariant_electronic_features(out), forces.norm(dim=1, keepdim=True)))
                if ref_out is not None:
                    polar = extract_polar_susceptibility_features(
                        out, ref_out, self._displacement(raw, ref_raw),
                        delta_forces=self._delta_forces(raw, ref_raw),
                    )
                    pairs.append(diagnose(*polar, center=False))
        finally:
            for module, training in modes.items():
                module.training = training
        if sites:
            h, z = zip(*sites)
            result["invariant"] = diagnose(torch.cat(h), torch.cat(z), center=True)
        if pairs:
            result["polar"] = {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}
        return result

    def evaluate_split(
        self, eval_ids: list[str], prefix: str = "val"
    ) -> dict[str, float]:
        self.model.eval()
        agg: dict[str, list[float]] = {}
        eval_rng = np.random.default_rng(self.cfg.seed + 9973)

        for sid in eval_ids:
            prep = self.prepared[sid]
            raw = prep.raw
            n_atoms = len(raw.atoms)
            probe_tuple = None
            rho_tgt = None
            if prep.has_density:
                assert prep.flat_deform is not None
                _, probe_tuple, rho_tgt, _ = prep.sample_voxels(
                    n_probes=min(4096, prep.flat_deform.size),
                    imp_frac=0.0,  # strictly uniform evaluation
                    rng=eval_rng,
                    device=self.dev,
                    dtype=self.dtype,
                )
            out = self.model.forward_graph(
                prep.graph_on(self.dev, self.dtype),
                compute_forces=(raw.forces is not None),
                compute_stress=(raw.stress is not None),
                probe_tuple=probe_tuple,
            )
            for key, value in self._scf_metrics(out).items():
                agg.setdefault(f"{prefix}_{key}", []).append(value)
            if raw.energy is not None:
                agg.setdefault(f"{prefix}_energy_mae_per_atom", []).append(
                    abs(float(out["energy"].detach().item()) - raw.energy) / n_atoms
                )
            if raw.forces is not None:
                f_t = torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
                agg.setdefault(f"{prefix}_force_mae", []).append(
                    float((out["forces"].detach() - f_t).abs().mean().item())
                )
            if raw.stress is not None:
                s_t = torch.as_tensor(raw.stress, dtype=self.dtype, device=self.dev)
                agg.setdefault(f"{prefix}_stress_mae", []).append(
                    float((out["stress"].detach() - s_t).abs().mean().item())
                )
            if rho_tgt is not None:
                nelect = max(float(raw.nelect or n_atoms), 1.0)
                err = (out["probe_density"].detach() - rho_tgt).abs().mean().item()
                agg.setdefault(f"{prefix}_density_pct", []).append(
                    100.0 * raw.volume * err / nelect
                )
            if raw.dos_ef is not None and "dos_ef" in out:
                agg.setdefault(f"{prefix}_dos_mae_per_atom", []).append(
                    abs(float(out["dos_ef"].detach().item()) - raw.dos_ef) / n_atoms
                )

        return {k: float(np.mean(v)) for k, v in agg.items()}

    def evaluate_validation(self) -> dict[str, float]:
        if not self.val_ids:
            return {}
        return self.evaluate_split(self.val_ids, prefix="val")

    def evaluate_test(self) -> dict[str, float]:
        if not self.test_ids:
            return {}
        return self.evaluate_split(self.test_ids, prefix="test")

    def fit(self, save_path: str | Path | None = None) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        best_score = float("inf")

        for ep in range(1, self.cfg.epochs + 1):
            self.refresh_reference_cache()
            order = self.shuffle_rng.permutation(len(self.train_ids)).tolist()
            ep_stats: dict[str, list[float]] = {}
            half = max(1, len(order) // 2)
            for step_i, idx in enumerate(order):
                if step_i == half:
                    self.refresh_reference_cache()
                m = self.step_sample(self.train_ids[idx])
                for k, v in m.items():
                    ep_stats.setdefault(k, []).append(v)

            summary = {k: float(np.mean(v)) for k, v in ep_stats.items()}
            summary["epoch"] = float(ep)
            val_metrics = self.evaluate_validation()
            for m_key, m_val in (*summary.items(), *val_metrics.items()):
                if not math.isfinite(float(m_val)):
                    raise RuntimeError(
                        f"Non-finite metric {m_key!r}={m_val} at epoch {ep}; refusing checkpoint update."
                    )
            summary.update(val_metrics)
            history.append(summary)
            if val_metrics:
                vf_mev = 1000.0 * val_metrics.get("val_force_mae", 0.0)
                vr_pct = val_metrics.get("val_density_pct", 0.0)
                print(
                    f"  [Epoch {ep:02d}/{self.cfg.epochs:02d}] loss={summary['loss']:.4f} | "
                    f"val_F={vf_mev:.2f} meV/A | val_rho={vr_pct:.3f}%",
                    flush=True,
                )
            else:
                tf_mev = 1000.0 * summary.get("force_mae", 0.0)
                print(
                    f"  [Epoch {ep:02d}/{self.cfg.epochs:02d}] loss={summary['loss']:.4f} | "
                    f"train_F={tf_mev:.2f} meV/A (no val split)",
                    flush=True,
                )

            if self.cfg.select_metric == "loss":
                score = summary.get("loss", float("inf"))
            elif "val_force_mae" in val_metrics:
                if self.cfg.select_metric == "joint" and "val_density_pct" in val_metrics:
                    score = (
                        1000.0 * val_metrics["val_force_mae"]
                        + 4.0 * val_metrics["val_density_pct"]
                    )
                else:
                    # Default ('force'): uniform primary criterion across all ablation arms
                    score = 1000.0 * val_metrics["val_force_mae"]
            elif "val_density_pct" in val_metrics:
                score = val_metrics["val_density_pct"]
            elif "val_energy_mae_per_atom" in val_metrics:
                score = 1000.0 * val_metrics["val_energy_mae_per_atom"]
            elif "force_mae" in summary:
                score = 1000.0 * summary["force_mae"]
            else:
                score = summary.get("loss", float("inf"))

            if not math.isfinite(score):
                raise RuntimeError(
                    f"Non-finite checkpoint selection score at epoch {ep}: score={score}"
                )
            if save_path is not None and score <= best_score:
                best_score = score
                self.model.save_checkpoint(save_path, extra=dict(epoch=ep, metrics=summary))

        return history
