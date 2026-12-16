"""Paired VASP bands on ten H-free, perturbed cells from the 6.3.2 reference subset.

Run from the experiment root, first `bash scripts/world_v2_bands.sh baselines`,
then `bash scripts/world_v2_bands.sh world` after grids/ready.json is available.
When all jobs finish, use `python scripts/world_v2_bands.py summarize`.
Each band calculation uses identical, atomic PAW on-site occupancies from VASP
ICHARG=12. The archived baseline grids are stripped of their learned augmentation
before rerunning. Archived results with learned augmentation are kept separately.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess

from ase.io import read
import numpy as np


REF = Path("/path/to/hpc_home/running/Gemini_xbridge/scf_band100_pert")
IDS = (
    "mp-1009831",
    "mp-1062805",
    "mp-978489",
    "mp-10733",
    "mp-1080202",
    "mp-631512",
    "mp-761111",
    "mp-13067",
    "mp-1220374",
    "mp-7917",
)
BASELINES = ("edengnn", "pxd_dft1616")
WORLD = ("converged", "frozen_trial")
GRIDS = Path("grids")
WORK = Path("bands")
MARKER = b"augmentation occupancies"


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference(mid):
    root = REF / "crystals" / mid
    items = json.loads((REF / "manifest100.json").read_text())
    item = next(it for it in items if it["material_id"] == mid)
    atoms = read(root / "common/POSCAR", format="vasp")
    require(1 not in atoms.numbers and item["server"] == "hpc-cluster", mid)
    require(atoms.get_chemical_formula() == item["formula"], mid)
    return root, item, atoms


def grid_bytes(mid, model, item, atoms):
    if model in BASELINES:
        src = REF / "crystals" / mid / "chgcars" / f"{model}_aug.CHGCAR.gz"
        with gzip.open(src, "rb") as f:
            data, sep, _ = f.read().partition(MARKER)
        require(sep, src)
    else:
        ready = json.loads((GRIDS / "ready.json").read_text())
        src = GRIDS / mid / model / "CHGCAR"
        data = src.read_bytes()
        require(digest(data) == ready["sha256"][mid][model], src)
    require(MARKER not in data and data.endswith(b"\n"), src)
    # Read only the VASP5 Direct header and sites. Otherwise ASE may interpret
    # the grid dimensions and first grid row as velocities.
    lines = data.split(b"\n", 10 + len(atoms))
    stream = io.StringIO(b"\n".join(lines[:-2]).decode("ascii"))
    actual = read(stream, format="vasp")
    require(np.array_equal(actual.numbers, atoms.numbers), src)
    np.testing.assert_allclose(actual.cell.array, atoms.cell.array, atol=1e-8, rtol=0)
    delta = actual.get_scaled_positions() - atoms.get_scaled_positions()
    np.testing.assert_allclose(delta - np.rint(delta), 0, atol=1e-8)
    require(list(map(int, lines[-2].split())) == item["grid"], src)
    vals = np.fromstring(lines[-1], sep=" ")
    require(len(vals) == np.prod(item["grid"]) and np.isfinite(vals).all(), src)
    return data


def check_vasp(folder, icharg):
    out = (folder / "OUTCAR").read_text(errors="replace")
    require(out.lstrip().startswith("vasp.6.3.2 "), folder)
    require(re.search(rf"ICHARG\s*=\s*{icharg}\s+charge:", out), folder)
    require("aborting loop because EDIFF is reached" in out, folder)
    require("General timing and accounting" in out, folder)
    if icharg in (11, 12):
        require(
            "charge density and potential remain constant during run" in out, folder
        )
        require(re.search(r"LMAXMIX\s*=\s*6\s", out), folder)
    if icharg == 11:
        log = (folder / "vasp.stdout").read_text()
        require(
            "charge-density read from file" in log
            and "RD_RHO_PAW" not in log
            and "initial charge density was supplied" in out,
            folder,
        )
    return out


def atomic_tail(folder, natoms):
    check_vasp(folder, 12)
    data = (folder / "CHGCAR").read_bytes()
    tail = data[data.index(MARKER) :]
    blocks = tail.split(MARKER)[1:]
    require(len(blocks) == natoms, folder)
    for i, block in enumerate(blocks, start=1):
        header, values = block.split(b"\n", 1)
        site, nvals = map(int, header.split())
        vals = np.fromstring(values, sep=" ")
        require(site == i and nvals == len(vals) and np.isfinite(vals).all(), folder)
    return tail


def launch(mid, model):
    root, item, atoms = reference(mid)
    dst = WORK / mid / model
    require(not os.uname().nodename.startswith("login"), "run via jsub")
    common = root / "common"
    inputs = {name: (common / name).read_bytes() for name in ("POSCAR", "POTCAR")}
    incar = (root / "vasp/dft_band/INCAR").read_text()
    require("ICHARG = 11" in incar and "LCHARG = .FALSE." in incar, mid)
    if model == "atomic":
        incar = incar.replace("ICHARG = 11", "ICHARG = 12").replace(
            "LCHARG = .FALSE.", "LCHARG = .TRUE."
        )
        inputs["KPOINTS"] = b"Gamma\n0\nGamma\n1 1 1\n0 0 0\n"
    else:
        inputs["KPOINTS"] = (common / "KPOINTS_band").read_bytes()
        inputs["CHGCAR"] = grid_bytes(mid, model, item, atoms) + atomic_tail(
            WORK / mid / "atomic", len(atoms)
        )
    inputs["INCAR"] = incar.encode()
    hashes = {key: digest(data) for key, data in inputs.items()}
    done = dst / "complete.json"
    if done.exists():
        require(hashes == json.loads(done.read_text())["input_sha256"], dst)
        check_vasp(dst, 12 if model == "atomic" else 11)
        return
    dst.mkdir(parents=True, exist_ok=True)
    for name, data in inputs.items():
        (dst / name).write_bytes(data)
    print("VASP", dst, flush=True)
    with (
        (dst / "vasp.stdout").open("wb") as out,
        (dst / "vasp.stderr").open("wb") as err,
    ):
        subprocess.run(
            ["mpirun", "-np", "8", "vasp_std"],
            cwd=dst,
            stdout=out,
            stderr=err,
            check=True,
        )
    check_vasp(dst, 12 if model == "atomic" else 11)
    if model == "atomic":
        atomic_tail(dst, len(atoms))
    else:
        eigenval(dst, item)
    done.write_text(
        json.dumps(
            dict(
                host=os.uname().nodename,
                input_sha256=hashes,
                eigenval_sha256=digest((dst / "EIGENVAL").read_bytes()),
            ),
            indent=2,
        )
    )


def eigenval(folder, item):
    check_vasp(folder, 11)
    data = (folder / "EIGENVAL").read_bytes()
    lines = iter(data.decode("ascii").splitlines())
    require(int(next(lines).split()[-1]) == 1, folder)
    for _ in range(4):
        next(lines)
    ne, nk, nb = map(int, next(lines).split())
    require((ne, nk, nb) == (item["nelect"], item["nk_band"], item["nbands"]), folder)
    kpoints = np.empty((nk, 4))
    energies = np.empty((nk, nb))
    for k in range(nk):
        kpoints[k] = list(
            map(float, next(line for line in lines if line.strip()).split())
        )
        for b in range(nb):
            idx, energy, _ = next(lines).split()
            require(int(idx) == b + 1, folder)
            energies[k, b] = float(energy)
    require(np.isfinite(energies).all(), folder)
    return kpoints, energies, digest(data)


def gap(energies, ne):
    occupied = int(ne // 2)
    require(ne % 2 == 0 and 0 < occupied < energies.shape[1], ne)
    return max(
        0.0, float(energies[:, occupied].min() - energies[:, occupied - 1].max())
    )


def metrics(pred, target, mask, ne):
    diff = pred[mask] - target[mask]
    shift = float(diff.mean())
    return dict(
        mae_band_meV=1000 * float(np.abs(diff).mean()),
        mae_aligned_meV=1000 * float(np.abs(diff - shift).mean()),
        mean_shift_meV=1000 * shift,
        gap_eV=gap(pred, ne),
        gap_err_meV=1000 * abs(gap(pred, ne) - gap(target, ne)),
    )


def summarize(phase):
    with (REF / "results_pert100.csv").open() as fh:
        archived = {row["material_id"]: row for row in csv.DictReader(fh)}
    include = {"all": BASELINES + WORLD, "baselines": BASELINES, "archive": ()}[phase]
    rows, arrays = [], {}
    for mid in IDS:
        root, item, atoms = reference(mid)
        vasp = root / "vasp"
        out = check_vasp(vasp / "dft_scf", 2)
        ef = float(re.findall(r"E-fermi\s*:\s*([-+\d.]+)", out)[-1])
        kpts, target, sha = eigenval(vasp / "dft_band", item)
        mask = target >= ef - 4
        ne = item["nelect"]
        require(
            mask.any()
            and np.isclose(gap(target, ne), float(archived[mid]["gap_dft_eV"])),
            mid,
        )
        row = dict(
            item,
            efermi_scf_eV=ef,
            gap_dft_eV=gap(target, ne),
            n_states=int(mask.sum()),
            eigenval_sha256={"vasp_scf": sha},
            metrics={"vasp_scf": metrics(target, target, mask, ne)},
        )
        row["input_sha256"] = {
            name: digest((vasp / "dft_band" / name).read_bytes())
            for name in ("POSCAR", "POTCAR", "KPOINTS", "INCAR")
        }
        arrays[mid + "_kpoints"] = kpts
        arrays[mid + "_vasp_scf"] = target
        if include:
            tail = atomic_tail(WORK / mid / "atomic", len(atoms))
            row["atomic_occupancies_sha256"] = digest(tail)
        sources = {f"{m}_archived": vasp / f"band_{m}_aug" for m in BASELINES}
        sources.update({m: WORK / mid / m for m in include})
        for name, folder in sources.items():
            k, values, sha = eigenval(folder, item)
            np.testing.assert_array_equal(k, kpts)
            row["eigenval_sha256"][name] = sha
            arrays[mid + "_" + name] = values
            result = metrics(values, target, mask, ne)
            row["metrics"][name] = result
            for fn, expected_hash in row["input_sha256"].items():
                require(digest((folder / fn).read_bytes()) == expected_hash, folder)
            if name.endswith("_archived"):
                model = name.removesuffix("_archived")
                for key in ("mae_band_meV", "mae_aligned_meV", "gap_err_meV"):
                    expected = float(archived[mid][f"{key}_{model}"])
                    np.testing.assert_allclose(result[key], expected, atol=1e-8, rtol=0)
            else:
                done = json.loads((folder / "complete.json").read_text())
                require(sha == done["eigenval_sha256"], folder)
                grid = grid_bytes(mid, name, item, atoms)
                hashes = dict(row["input_sha256"], CHGCAR=digest(grid + tail))
                require(hashes == done["input_sha256"], folder)
                require(
                    digest((folder / "CHGCAR").read_bytes()) == hashes["CHGCAR"], folder
                )
                row.setdefault("grid_sha256", {})[name] = digest(grid)
        rows.append(row)
    summary = {}
    for model, columns in rows[0]["metrics"].items():
        summary[model] = {}
        for key in columns:
            values = [row["metrics"][model][key] for row in rows]
            summary[model][key] = dict(
                mean=float(np.mean(values)), median=float(np.median(values))
            )
    data = dict(
        n_cases=len(rows),
        reference=str(REF),
        reference_csv_sha256=digest((REF / "results_pert100.csv").read_bytes()),
        n_h_free=len(rows),
        n_rattle=sum(row["arm"] == "rattle" for row in rows),
        n_strain=sum(row["arm"] == "strain" for row in rows),
        vasp="6.3.2",
        icharg=11,
        reference_bands="ICHARG=11 on the converged VASP ICHARG=2 SCF density. "
        "All paths, structures, POTCARs, INCARs and band counts are matched.",
        comparison="All states E_DFT >= E_F(DFT SCF) - 4 eV. Align by per-cell mean "
        "signed error on that mask. Aggregate equally over crystals.",
        augmentation="Identical VASP ICHARG=12 POTCAR atomic PAW occupancies, LMAXMIX=6. "
        "Suffix _archived denotes historical learned EdenGNN augmentation.",
        summary=summary,
        cases=rows,
    )
    if phase == "all":
        data["checkpoint_sha256"] = json.loads((GRIDS / "ready.json").read_text())[
            "checkpoint_sha256"
        ]
    out = Path("bands.json" if phase == "all" else f"bands_{phase}.json")
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if phase == "all":
        np.savez_compressed("bands_eigenvalues.npz", **arrays)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ids", "baselines", "world", "summarize"))
    parser.add_argument("mid", nargs="?", choices=IDS)
    parser.add_argument(
        "--phase", choices=("all", "baselines", "archive"), default="all"
    )
    args = parser.parse_args()
    if args.action == "ids":
        print(*IDS)
    elif args.action == "summarize":
        summarize(args.phase)
    else:
        require(args.mid, "material ID required")
        for model in ("atomic", *BASELINES) if args.action == "baselines" else WORLD:
            launch(args.mid, model)
