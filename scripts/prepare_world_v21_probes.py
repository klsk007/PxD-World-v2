"""Cache DFT-1616 voxel targets in the exact reference training RNG order.

Run from the experiment root on hpc-cluster. Row zero holds the validation
voxels, rows 1..56 the 1024 training voxels. Unused indices are -1.
The separate --verify-only step compares the saved arrays to the upstream
CachedDFTSample class with its original environment on PYTHONPATH.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
import time

from ase.data import chemical_symbols
import numpy as np


HOME = Path("/path/to/hpc_home")
RUN = HOME / "running"
BRIDGE = RUN / "Gemini_xbridge"
ROOTS = [
    (RUN / "pxd_chgcar1544_v210/cache", 1544),
    (BRIDGE / "dft_v211/cache_w40", 40),
    (BRIDGE / "dft_v211/cache_lowdim32", 32),
]
PSEUDO = RUN / "eden50_eq_20261122/blind1000/pseudo.json"
LIBRARY = HOME / "bin/potcar/PBE"
SAMPLER = BRIDGE / "train_attnres_dft1616.py"
CHECK_IDS = (0, 1543, 1544, 1583, 1584, 1615)
CACHE = Path("probes.npz")
MANIFEST = Path("probes_manifest.json")
SEED, EPOCHS, HALF, MAX_VAL = 42, 56, 512, 2048


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def discover():
    dirs = []
    for base, n in ROOTS:
        group = sorted(p for p in base.iterdir() if p.is_dir() and (p / "ready.json").is_file())
        assert len(group) == n, (base, n, len(group))
        dirs.extend(group)
    assert len({p.name for p in dirs}) == len(dirs) == 1616
    return dirs


def potcars():
    library = {}
    pseudo = json.loads(PSEUDO.read_text())
    for item in pseudo:
        element = item["element"]
        path = LIBRARY / item["pseudo_name"]
        if path.is_file():
            data = path.read_bytes()
            assert hashlib.sha256(data).hexdigest() == item["potcar_hash"], str(path)
            assert element not in library
            library[element] = data
    return library


def blind_intersection(ids):
    overlap = {}
    for rel in ["bench500/bench500_scores.csv", "scf_band100_pert/results_pert100.csv"]:
        with (BRIDGE / rel).open(newline="") as stream:
            blind = {row["material_id"] for row in csv.DictReader(stream)}
        overlap[rel] = dict(n_materials=len(blind), shared_material_ids=sorted(set(ids) & blind))
    return overlap


def draws(shape):
    """Draw all CDF quantiles before materializing any density or CDF."""
    rng = np.random.default_rng(SEED)
    size = shape.prod(axis=1, dtype=np.int64)
    n = len(shape)
    nval = np.empty(n, np.int32)
    order = np.empty((EPOCHS, n), np.int32)
    indices = np.full((n, EPOCHS + 1, MAX_VAL), -1, np.int32)
    quantile = np.empty((n, EPOCHS, HALF), np.float64)
    check = {i: [] for i in CHECK_IDS}
    for i, total in enumerate(size):
        assert 1 < total < 2**31
        nval[i] = max(1, min(MAX_VAL, int(round(int(total) * 0.02))))
        if i in check:
            check[i].append(rng.bit_generator.state)
        indices[i, 0, :nval[i]] = np.sort(rng.choice(int(total), size=int(nval[i]), replace=False))
    for ep in range(EPOCHS):
        order[ep] = rng.permutation(n)
        for i in order[ep]:
            if i in check:
                check[i].append(rng.bit_generator.state)
            indices[i, ep + 1, :HALF] = rng.integers(0, int(size[i] - nval[i]), size=HALF)
            quantile[i, ep] = rng.random(HALF)
    return nval, order, indices, quantile, check


def grid_shape(path):
    return np.load(path / "total.npy", mmap_mode="r", allow_pickle=False).shape


def write_manifest(data):
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(MANIFEST)


def prepare(dirs, workers):
    started = time.monotonic()
    lib = potcars()
    ids = np.array([d.name for d in dirs])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        shape = np.asarray(list(pool.map(grid_shape, dirs)), dtype=np.int32)
    assert shape.shape == (len(dirs), 3)
    nval, order, indices, quantile, _ = draws(shape)
    target = np.zeros_like(indices, dtype=np.float32)
    weights = np.empty_like(quantile, dtype=np.float32)
    pct_scale = np.empty(len(dirs), dtype=np.float64)

    def materialize(i):
        path = dirs[i]
        ready = json.loads((path / "ready.json").read_text())
        with np.load(path / "geometry.npz", allow_pickle=False) as geometry:
            species = [chemical_symbols[z] for z, _ in groupby(geometry["numbers"])]
            vol = abs(float(np.linalg.det(geometry["cell"].astype(np.float64))))
        paw = hashlib.sha256()
        for symbol in species:
            paw.update(lib.get(symbol, b""))
        total = np.load(path / "total.npy", mmap_mode="r", allow_pickle=False)
        sad = np.load(path / "sad.npy", mmap_mode="r", allow_pickle=False)
        assert total.shape == sad.shape == tuple(shape[i])
        ne = float(np.asarray(total, dtype=np.float64).mean() * vol)
        pct_scale[i] = 100.0 * vol / ne
        delta = (np.asarray(total, dtype=np.float32) - np.asarray(sad, dtype=np.float32)).ravel()
        val = indices[i, 0, :nval[i]]
        target[i, 0, :nval[i]] = delta[val]
        mask = np.ones(delta.size, dtype=bool)
        mask[val] = False
        train = np.flatnonzero(mask)
        imp = np.abs(delta[train]).astype(np.float64)
        imp += float(imp.mean()) * 0.05 + 1e-8
        imp /= imp.sum()
        cdf = np.cumsum(imp)
        cdf[-1] = 1.0
        pos = np.clip(np.searchsorted(cdf, quantile[i], side="right"), 0, len(train) - 1)
        iw = np.clip(1.0 / (len(train) * imp[pos]), 0.1, 5.0).astype(np.float32)
        for ep, row in enumerate(iw):
            weights[i, ep] = row / max(float(row.mean()), 1e-8)
        rows = indices[i, 1:, :2 * HALF]
        rows[:, :HALF] = train[rows[:, :HALF]]
        rows[:, HALF:] = train[pos]
        assert mask[rows].all()
        target[i, 1:, :2 * HALF] = delta[rows]
        return dict(id=path.name, species=species, nelect=ne, nval=int(nval[i]),
                    shape=shape[i].tolist(), chgcar_sha256=ready["chgcar_sha"],
                    potcar_sha256=ready["potcar_sha"], mapped_sha256=paw.hexdigest(),
                    paw_match=ready["potcar_sha"] == paw.hexdigest())

    print("Presampled validation and 56 training epochs", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, row in enumerate(pool.map(materialize, range(len(dirs))), 1):
            records.append(row)
            if count % 100 == 0 or count == len(dirs):
                print(f"{count}/{len(dirs)} grids in {time.monotonic()-started:.1f} s", flush=True)
    assert all(np.isfinite(a).all() for a in (target, weights, pct_scale))
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, shape=shape, nval=nval, indices=indices, order=order,
             target=target, weights=weights, pct_scale=pct_scale)
    tmp.replace(CACHE)
    elements = sorted({s for row in records for s in row["species"]})
    details = dict(roots={str(path): n for path, n in ROOTS}, n_structures=len(records),
                   rng_seed=SEED, epochs=EPOCHS, n_uniform=HALF, n_importance=HALF,
                   validation_fraction=0.02, validation_cap=MAX_VAL, n_validation=int(nval.sum()),
                   n_elements=len(elements), elements=elements, missing_paw=sorted(set(elements)-set(lib)),
                   n_verified_pseudo_files=len(lib), n_matches=sum(r["paw_match"] for r in records),
                   paw_mismatches=[r["id"] for r in records if not r["paw_match"]],
                   blind_id_checks=blind_intersection(ids.tolist()), numpy=np.__version__,
                   cache_sha256=digest(CACHE), sampler_sha256=digest(SAMPLER),
                   pseudo_sha256=digest(PSEUDO), wall_seconds=time.monotonic()-started)
    write_manifest(dict(**details, records=records))
    print(json.dumps(details), flush=True)


def verify(dirs):
    """Replay both ends of every source group with the reference sampler."""
    import torch
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([slice])
    sys.path.insert(0, str(BRIDGE))
    from train_attnres_dft1616 import CachedDFTSample, discover_1616_dirs

    assert dirs == discover_1616_dirs()
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["cache_sha256"] == digest(CACHE)
    with np.load(CACHE, allow_pickle=False) as data:
        assert [d.name for d in dirs] == data["ids"].tolist()
        nval, order, _, _, states = draws(data["shape"])
        assert np.array_equal(nval, data["nval"])
        assert np.array_equal(order, data["order"])
        indices, target, weights = data["indices"], data["target"], data["weights"]
        pct = data["pct_scale"]
    rng = np.random.default_rng(SEED)
    for i in CHECK_IDS:
        rng.bit_generator.state = states[i][0]
        sample = CachedDFTSample(dirs[i], rng)
        assert sample.pct_scale == pct[i]
        assert np.array_equal(indices[i, 0, :nval[i]], sample.val_idx)
        assert np.array_equal(target[i, 0, :nval[i]], sample.val_target.numpy())
        # Return flat voxel indices in place of enumerating neighbors. This
        # intercepts only the post-sampling geometry work of the reference.
        sample.probes.neighbors = lambda ijk: np.ravel_multi_index(ijk.T, sample.shape)
        for ep in range(EPOCHS):
            rng.bit_generator.state = states[i][ep+1]
            idx, y, n_u, w = sample.sample_train_probes(2 * HALF, rng)
            assert n_u == HALF
            assert np.array_equal(idx, indices[i, ep+1, :2 * HALF])
            assert np.array_equal(y.numpy(), target[i, ep+1, :2 * HALF])
            assert np.array_equal(w.numpy(), weights[i, ep])
    manifest["reference_validation"] = dict(
        sampler="train_attnres_dft1616.CachedDFTSample", ordered_directory_match=len(dirs),
        checked_ids=[dirs[i].name for i in CHECK_IDS], training_draws=len(CHECK_IDS) * EPOCHS,
        validation_draws=len(CHECK_IDS), bitwise_equal=True)
    write_manifest(manifest)
    print(json.dumps(manifest["reference_validation"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        verify(discover())
    else:
        prepare(discover(), args.workers)
