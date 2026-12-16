"""Verify and reuse v2.0 atomic occupancies and baseline bands, then run v2.1.

Use the unchanged world_v2_bands implementation for all VASP operations.
Every transferred file stays in the cluster experiment directory.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from world_v2_bands import BASELINES, IDS, WORK, WORLD, digest, launch, require, summarize


V2 = Path("../pxd_world_v2_dft1616")
V2_BANDS_SHA = "0c7764b983912a53c9c6d9d2af1e49b6957a0bf3819affa754ff2546cfebd270"


def reuse():
    """Copy exact reference jobs without linking writable files to v2.0."""
    require(V2.resolve() != Path.cwd(), "use a fresh v2.1 working directory")
    source = (V2 / "bands.json").read_bytes()
    require(digest(source) == V2_BANDS_SHA, "v2.0 bands manifest has changed")
    records = json.loads(source)["cases"]
    require([row["material_id"] for row in records] == list(IDS), "unexpected VASP cases")
    for mid in IDS:
        for model in ("atomic", *BASELINES):
            src, dst = V2 / WORK / mid / model, WORK / mid / model
            require(not dst.is_symlink(), dst)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                    copied = Path(tmp) / model
                    copied.mkdir()
                    for name in ("POSCAR", "POTCAR", "INCAR", "KPOINTS", "CHGCAR",
                                 "OUTCAR", "EIGENVAL", "vasp.stdout", "complete.json"):
                        shutil.copyfile(src / name, copied / name)
                    copied.rename(dst)
            done = json.loads((dst / "complete.json").read_text())
            for name, sha in done["input_sha256"].items():
                require(digest((dst / name).read_bytes()) == sha, dst / name)
            require(digest((dst / "EIGENVAL").read_bytes()) == done["eigenval_sha256"], dst)

    # Recompute all scores and hashes using the archived DFT references and
    # freshly checked VASP output, including the unmodified ICHARG=12 tails.
    summarize("baselines")
    data = json.loads(Path("bands_baselines.json").read_text())
    for current, old in zip(data["cases"], records, strict=True):
        for key in ("material_id", "atomic_occupancies_sha256", "input_sha256"):
            require(current[key] == old[key], (old["material_id"], key))
        for key in ("grid_sha256", "eigenval_sha256", "metrics"):
            for model, value in current[key].items():
                require(value == old[key][model], (old["material_id"], key, model))
    Path("bands_reuse.json").write_text(json.dumps(dict(
        source=str(V2.resolve()), bands_sha256=V2_BANDS_SHA, cases=IDS,
        verified_models=("atomic", *BASELINES),
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["reuse", "ids", "world", "baselines", "summarize"])
    parser.add_argument("mid", nargs="?", choices=IDS)
    args = parser.parse_args()
    if args.action == "reuse":
        reuse()
    elif args.action == "ids":
        print(*IDS)
    elif args.action == "summarize":
        summarize("all")
    else:
        require(args.mid, "material ID required")
        for model in WORLD if args.action == "world" else ("atomic", *BASELINES):
            launch(args.mid, model)
