"""Full FFT-grid evaluation of one analytical PxD-World checkpoint in two SCF modes.

Run with --suite all [--shard i --shards N]. The VASP export cases run first,
then the remaining pert100 cases and the rest of the canonical 578 pairs.
All outputs are confined to --out-dir. The same command resumes complete
cases, and --suite summary rechecks their hashes and rebuilds the reports.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import tempfile
import time

from ase.io import read as ase_read
import numpy as np
import torch

from pxd_epc.graph import ProbeMesh
from pxd_epc.physical_basis import AnalyticalPhysicalBasisDecoder
from pxd_epc.vasp_io import (
    _read_chgcar_grid_floats, _read_vasp_header_from_stream, compute_sad_from_potcar,
)
from e3nn import o3


ROOT = Path("/path/to/hpc_home/running/Gemini_xbridge")
MODES = ("converged", "frozen_trial")
BASELINES = ("edengnn", "pxd_dft1616")
BANDS = (
    "mp-1009831", "mp-1062805", "mp-978489", "mp-10733", "mp-1080202",
    "mp-631512", "mp-761111", "mp-13067", "mp-1220374", "mp-7917",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def read_csv(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result = {r["material_id"]: r for r in rows}
    if len(rows) != len(result):
        raise ValueError(f"Repeated material in {path}")
    return result


def load_grid(folder, shape, nelect):
    """Use POSCAR precision for prediction, V*rho in file order for scoring."""
    atoms = ase_read(folder / "POSCAR", format="vasp")
    atoms.set_scaled_positions(atoms.get_scaled_positions(wrap=True))
    path = folder / "CHGCAR.gz"
    with gzip.open(path, "rt", encoding="latin1") as f:
        header, _ = _read_vasp_header_from_stream(f, path)
        line = next(line for line in f if line.strip())
        if tuple(map(int, line.split())) != shape:
            raise ValueError(f"Grid mismatch in {path}")
        target = _read_chgcar_grid_floats(f, math.prod(shape), path).reshape(shape, order="F")
    if abs(target.mean() - nelect) > 0.005:
        raise ValueError(f"DFT NELECT mismatch in {path}")
    np.testing.assert_array_equal(header.numbers, atoms.numbers)
    np.testing.assert_allclose(header.cell.array, atoms.cell.array, atol=1e-5, rtol=0)
    df = header.get_scaled_positions() - atoms.get_scaled_positions()
    np.testing.assert_allclose(df, np.rint(df), atol=1e-5, rtol=0)
    sad, valence = compute_sad_from_potcar(atoms, shape, folder / "POTCAR")
    if abs(valence - nelect) > 1e-4:
        raise ValueError(f"PAW valence mismatch in {folder}: {valence} vs {nelect}")
    return atoms, target, sad, header.get_volume()


@torch.no_grad()
def reconstruct_both(decoder, atoms, shape, coeffs, chunk=524288):
    """Batched FP64 equivalent of decoder.field, sharing solid harmonics.

    Enumerate integer voxel offsets around each site, wrapping their *indices*
    only. This retains every periodic image even in skewed or very small cells.
    The reciprocal metric bounds each coordinate of the sphere, and rounding
    the atom to its nearest voxel adds at most half a step along each axis.
    """
    device = coeffs[0].device
    z = torch.as_tensor(atoms.numbers.copy(), device=device)
    size = torch.tensor(shape, device=device)
    steps = atoms.cell.array / np.asarray(shape)[:, None]
    center = atoms.get_scaled_positions() * np.asarray(shape)
    origin = torch.tensor(np.rint(center).astype(np.int64), device=device)
    shift = torch.tensor((np.rint(center) - center) @ steps, device=device)
    radius = decoder.cutoff
    extent = np.ceil(radius * np.linalg.norm(np.linalg.inv(steps), axis=0) + 0.5).astype(int)
    axes = [torch.arange(-n, n + 1, device=device) for n in extent]
    offsets = torch.cartesian_prod(*axes)
    vectors = offsets.double() @ torch.tensor(steps, device=device)
    keep = vectors.square().sum(-1) <= (radius + 0.5 * np.linalg.norm(steps, axis=1).sum()) ** 2
    vectors, offsets = vectors[keep], offsets[keep]

    # Per atom the columns store [all shells of SCF, all shells of trial].
    coeff = torch.stack(coeffs, dim=1).double()
    scaled = coeff * decoder.amplitude[z][:, None, :, decoder.l_index]
    mat = scaled.flatten(1, 2).transpose(1, 2).contiguous()
    sigma = decoder.sigma[z][:, None, :]
    values = coeff.new_zeros((math.prod(shape), len(MODES)))
    stride = max(1, chunk // len(atoms))
    for start in range(0, len(offsets), stride):
        sl = slice(start, start + stride)
        vec = vectors[None, sl, :] + shift[:, None, :]
        solid = o3.spherical_harmonics(
            list(range(decoder.l_max + 1)), vec[..., [1, 2, 0]],
            normalize=False, normalization="integral",
        )
        env = decoder._envelope(vec.square().sum(-1, keepdim=True), sigma)
        angular = torch.bmm(solid, mat).unflatten(-1, (len(MODES), decoder.n_shells))
        delta = (angular * env[:, :, None, :]).sum(-1)
        i, j, k = ((offsets[None, sl, :] + origin[:, None, :]) % size).unbind(-1)
        flat = (i * shape[1] + j) * shape[2] + k
        values.index_add_(0, flat.flatten(), delta.flatten(0, 1))

    # An independent cKDTree image search and the public decoder on every cell.
    probes = np.linspace(0, len(values) - 1, min(257, len(values)), dtype=int)
    pairs = ProbeMesh(atoms, shape, cutoff=radius).query_flat_indices(probes, dtype=np.float64)
    pairs = tuple(torch.tensor(x, device=device) for x in pairs)
    native = torch.stack([decoder.field(c.double(), z, *pairs, count=len(probes)) for c in coeffs], dim=1)
    diff = (values[torch.as_tensor(probes, device=device)] - native).abs().max().item()
    if not diff < 1e-10:
        raise ValueError(f"Batched grid reconstruction failed parity, max |delta|={diff}")
    return values.T.contiguous().view(len(MODES), *shape).cpu().numpy(), diff


def export_chgcar(path, mid, mode, atoms, q):
    """Plain scalar VASP grid. The bands script adds atomic PAW occupancies."""
    if 1 in atoms.numbers or not np.isfinite(q).all():
        raise ValueError(f"Invalid H-free band export for {mid}")
    path.parent.mkdir(parents=True, exist_ok=True)
    species = [(s, len(list(g))) for s, g in groupby(atoms.get_chemical_symbols())]
    with tempfile.NamedTemporaryFile("w", dir=path.parent, newline="\n", delete=False) as f:
        f.write(f"{mid} PxD-World-v2 {mode}\n1.0\n")
        np.savetxt(f, atoms.cell.array, fmt="%.16f")
        f.write(" ".join(s for s, _ in species) + "\n")
        f.write(" ".join(str(n) for _, n in species) + "\nDirect\n")
        np.savetxt(f, atoms.get_scaled_positions(), fmt="%.16f")
        f.write("\n" + " ".join(map(str, q.shape)) + "\n")
        data = q.ravel(order="F")
        for start in range(0, len(data), 5):
            f.write("".join(f"{v:18.10E}" for v in data[start:start + 5]) + "\n")
    os.replace(f.name, path)
    return sha(path)


def score_frame(model, predict_coeff, args, mid, arm, frame, nelect, record):
    atoms, target, sad, header_volume = frame
    volume = atoms.get_volume()
    # EqV3 edge-frame sampling must be independent of shard count or resumption.
    torch.manual_seed(int(hashlib.sha256(f"{mid}/{arm}".encode()).hexdigest()[:8], 16))
    result = predict_coeff(model, atoms)
    coeffs = [result[m][0] for m in MODES]
    fields, diff = reconstruct_both(model.decoder, atoms, target.shape, coeffs)
    q_sad = sad.astype(np.float64) * volume
    metrics = dict(
        volume_A3=volume, nelect_dft=float(target.mean()), nelect_sad=float(q_sad.mean()),
        native_parity_max_abs_e_A3=diff, sad_erho_pct=float(100 * np.abs(q_sad - target).mean() / nelect),
    )
    record[arm] = metrics
    predictions = {}
    if arm == "pert" and mid in args.pert:
        # results_pert100.csv used the rounded CHGCAR header cell and FP32 DFT rho.
        dft = (target / header_volume).astype(np.float32).astype(np.float64)
        metrics["pert100_nelect_dft"] = float(volume * dft.mean())
    for mode, delta in zip(MODES, fields):
        delta *= volume
        raw_mean = float(delta.mean())
        raw_error = float(100 * np.abs(q_sad + delta - target).mean() / nelect)
        delta -= raw_mean  # remove only the G=0 quadrature residue
        q = q_sad + delta
        predictions[mode] = q
        stats = dict(result[mode][1])
        stats.update(
            grid_raw_abs_charge_e=abs(raw_mean), grid_removed_mean_e=raw_mean,
            grid_abs_charge_e=abs(float(delta.mean())),
            nelect_pred=float(q.mean()), total_abs_nelect_error_e=abs(float(q.mean()) - nelect),
            raw_erho_pct=raw_error, erho_pct=float(100 * np.abs(q - target).mean() / nelect),
        )
        if arm == "pert" and mid in args.pert:
            stats["pert100_raw_erho_pct"] = float(
                100 * np.abs((q + raw_mean) / volume - dft).mean() / dft.mean()
            )
            stats["pert100_erho_pct"] = float(100 * np.abs(q / volume - dft).mean() / dft.mean())
            if mid in BANDS:
                path = args.out_dir / "grids" / mid / mode / "CHGCAR"
                stats["chgcar_sha256"] = export_chgcar(path, mid, mode, atoms, q)
        metrics[mode] = stats
    return predictions, target


def load_case(args, mid):
    base = args.root / "bench500"
    locked = json.loads((base / "scores" / f"{mid}.json").read_text())
    bridge = json.loads((base / "scores_dft1616_v211_joint" / f"{mid}.json").read_text())
    if locked["material_id"] != mid or bridge["material_id"] != mid:
        raise ValueError(mid)
    rec = {k: locked[k] for k in ("material_id", "arm", "sites", "elements", "grid_shape", "nelect")}
    rec.update(
        checkpoint_sha256=args.digest, evaluator_sha256=args.evaluator,
        pxd_dft1616_sha256=bridge["ckpt_sha256"], edengnn=locked["scores"]["eden"],
        pxd_dft1616=bridge["scores"],
    )
    if mid in args.pert:
        rec["pert100"] = {m: float(args.pert[mid]["erho_" + m]) for m in BASELINES}
    arms = ("pert",) if args.suite == "pert100" else ("pert", "ref")
    frames = {a: load_grid(base / "inputs" / mid / a, tuple(rec["grid_shape"]), rec["nelect"]) for a in arms}
    return rec, frames


def score_case(args, model, predict_coeff, mid, case):
    rec, frames = case
    ne = rec["nelect"]
    pred, target = score_frame(model, predict_coeff, args, mid, "pert", frames["pert"], ne, rec)
    if "ref" in frames:
        ref, target0 = score_frame(model, predict_coeff, args, mid, "ref", frames["ref"], ne, rec)
        change = target - target0
        for mode in MODES:
            err = float(np.abs(pred[mode] - ref[mode] - change).mean())
            rec[mode] = dict(
                unperturbed_pct=rec["ref"][mode]["erho_pct"],
                perturbed_pct=rec["pert"][mode]["erho_pct"],
                redistribution_Ne_pct=100 * err / ne,
                redistribution_rel_pct=100 * err / max(float(np.abs(change).mean()), 1e-12),
            )
    save(args.cases / f"{mid}.json", rec)
    print(mid, *(f"{m}={rec['pert'][m]['erho_pct']:.6f}%" for m in MODES), flush=True)


def valid_case(args, mid, pair=False):
    path = args.cases / f"{mid}.json"
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    if rec["checkpoint_sha256"] != args.digest or rec["evaluator_sha256"] != args.evaluator:
        raise ValueError(f"Run provenance mismatch in {path}. Select a fresh --out-dir.")
    if pair and "ref" not in rec:
        return None
    return rec


def bands_ready(args):
    rows = [valid_case(args, mid) for mid in BANDS]
    if not all(rows):
        return
    hashes = {}
    for mid, row in zip(BANDS, rows):
        hashes[mid] = {}
        for mode in MODES:
            path = args.out_dir / "grids" / mid / mode / "CHGCAR"
            digest = sha(path)
            if digest != row["pert"][mode]["chgcar_sha256"]:
                raise ValueError(f"Grid checksum mismatch {path}")
            hashes[mid][mode] = digest
    save(args.out_dir / "grids/ready.json", dict(
        checkpoint_sha256=args.digest, material_ids=BANDS, modes=MODES, sha256=hashes,
    ))


def summarize(args, suite, required=False):
    pert = suite == "pert100"
    ids = sorted(args.pert if pert else args.bench)
    rows = [valid_case(args, mid, pair=not pert) for mid in ids]
    if not all(rows):
        if required:
            raise ValueError(f"{suite}: {rows.count(None)} incomplete cases")
        return
    if len({r["pxd_dft1616_sha256"] for r in rows}) != 1:
        raise ValueError("Multiple baseline checkpoints")
    frames = ("pert",) if pert else ("ref", "pert")
    summary = {}
    for name in BASELINES + MODES:
        if pert:
            errors = [r["pert100"][name] if name in BASELINES else r["pert"][name]["pert100_erho_pct"]
                      for r in rows]
            stats = dict(perturbed_pct=float(np.mean(errors)))
        else:
            stats = {key: float(np.mean([r[name][key] for r in rows])) for key in rows[0][name]}
        if name in MODES:
            grid = [r[arm][name] for r in rows for arm in frames]
            for key in ("analytic_abs_charge_e", "grid_raw_abs_charge_e", "grid_abs_charge_e",
                        "total_abs_nelect_error_e", "scf_iters", "scf_residual_rms",
                        "before_fp64_reprojection_abs_charge_e", "max_abs_q_change_e", "max_abs_p_change_eA"):
                vals = [g[key] for g in grid if g.get(key) is not None]
                if vals:
                    stats[f"{key}_mean"] = float(np.mean(vals))
                    stats[f"{key}_max"] = float(np.max(vals))
            stats["scf_converged_count"] = sum(bool(g["scf_converged"]) for g in grid)
            stats["n_grids"] = len(grid)
            for arm in frames:
                raw_key = "pert100_raw_erho_pct" if pert else "raw_erho_pct"
                stats[f"{arm}_raw_erho_pct"] = float(np.mean([r[arm][name][raw_key] for r in rows]))
        summary[name] = stats
    report = dict(
        suite=suite, n_materials=len(rows), n_grids=len(rows) * len(frames),
        n_elements=len(set(e for r in rows for e in r["elements"])),
        n_strain=sum(r["arm"] == "strain" for r in rows),
        n_rattle=sum(r["arm"] == "rattle" for r in rows),
        checkpoint_sha256=args.digest, evaluator_sha256=args.evaluator,
        baseline_pxd_dft1616_sha256=rows[0]["pxd_dft1616_sha256"],
        manifest_sha256=sha(args.pert_path if pert else args.bench_path),
        protocol=(
            "Mean per-material full-grid 100*mean(abs(rho-rho_DFT))/mean(rho_DFT), "
            "using the reference CHGCAR header volume and FP32 DFT density. Baselines from results_pert100.csv."
            if pert else
            "Canonical bench500_scores.csv pairs. Mean per-material 100*mean(abs(V*rho-Q_DFT))/NELECT. "
            "Redistribution uses differences in V*rho on the common fractional grid. "
            "Baselines from scores and scores_dft1616_v211_joint."
        ),
        integral="FP64 V*mean(delta_rho) before and after removal of the discrete G=0 component. "
                 "Total electron error additionally includes PAW SAD quadrature and FP32 storage.",
        native_parity_max_abs_e_A3=max(r[a]["native_parity_max_abs_e_A3"] for a in frames for r in rows),
        summary=summary, cases=rows,
    )
    save(args.out_dir / "density" / f"{suite}.json", report)
    print(suite, json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--suite", choices=["all", "bench500", "pert100", "summary"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards")
    args.digest = sha(args.checkpoint)
    args.evaluator = sha(Path(__file__))
    args.cases = args.out_dir / "density/cases"
    args.pert_path = args.root / "scf_band100_pert/results_pert100.csv"
    args.bench_path = args.root / "bench500/bench500_scores.csv"
    args.pert = read_csv(args.pert_path)
    args.bench = read_csv(args.bench_path)
    if (len(args.pert), len(args.bench)) != (100, 578) or not set(BANDS) <= args.pert.keys() <= args.bench.keys():
        raise ValueError("Unexpected locked benchmark IDs")
    if args.suite == "summary":
        bands_ready(args)
        summarize(args, "pert100", required=True)
        summarize(args, "bench500", required=True)
        return

    from train_pxd_world_v2_dft1616 import load_eval, predict_coeff

    model = load_eval(args.checkpoint, args.device)
    if not isinstance(model.decoder, AnalyticalPhysicalBasisDecoder) or list(model.decoder.parameters()):
        raise ValueError("Expected a zero-parameter analytical density decoder")
    groups = [list(BANDS), sorted(args.pert.keys() - set(BANDS))]
    if args.suite != "pert100":
        groups.append(sorted(args.bench.keys() - args.pert.keys()))
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, group in enumerate(groups):
            todo = [mid for mid in group[args.shard::args.shards]
                    if valid_case(args, mid, pair=args.suite != "pert100") is None]
            if todo:
                future = pool.submit(load_case, args, todo[0])
            for j, mid in enumerate(todo):
                case = future.result()
                if j + 1 < len(todo):
                    future = pool.submit(load_case, args, todo[j + 1])
                score_case(args, model, predict_coeff, mid, case)
                del case
                print(f"Group {i} {j+1}/{len(todo)}, elapsed {time.perf_counter()-start:.1f}s", flush=True)
            if i == 0:
                bands_ready(args)
            elif i == 1:
                summarize(args, "pert100")
            else:
                summarize(args, "bench500")


if __name__ == "__main__":
    main()
