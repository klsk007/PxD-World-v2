"""Fine-tune only the variational response of the analytical v2.1 model.

A minibatch has a displaced periodic structure and its live reference, plus
eight unrelated DFT-1616 replay cells. No blind labels enter selection.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace

import numpy as np
import torch

from prepare_world_v21_probes import blind_intersection
from train_pxd_world_v21_dft1616 import (
    ROOT, DIRS, NAME as PARENT, digest, field, load_eval, predict_coeff, read_sample,
    static_data, write, build_graph_inputs, prepare_atoms, ProbeMesh,
)
from pxd_epc.sadl import SusceptibilitySADLLoss, extract_polar_susceptibility_features
from pxd_epc.vasp_io import read_chgcar, compute_sad_from_potcar, read_vasp_trajectory_frames
from world_v2_packed import cell_factors, packed_forward, potentials, response

OLD = ROOT / "PxD_EPC/pxd_world_v21_dft1616"
HYD = ROOT / "PxD_EPC/hydride_vasp_v1/manifest.json"
BASE = OLD / (PARENT + ".pt")
PARENT_SHA = "fdd20fa67183ee2a3ca4049de168ec237d79227e82446ddf680ce3ddbbce7b7a"
NAME = "PxD-World-v22-Paired-SADL"
CHECKPOINT = Path(NAME + ".pt")
SEED = 2202
EPOCHS, REPLAY, BATCH = 32, 512, 8
STEPS = REPLAY // BATCH
PAIR_VOXELS, AMBIENT_VOXELS = 1024, 512


def read_hydride(rec):
    """DFT total minus the same POTCAR SAD on each endpoint, in e / A^3."""
    atoms, rho = read_chgcar(rec["chgcar"])
    atoms = prepare_atoms(atoms)
    if set(atoms.numbers) not in ({20, 1}, {57, 1}):
        raise ValueError("Unexpected paired composition")
    sad, ne = compute_sad_from_potcar(atoms, rho.shape, rec["potcar"])
    assert abs(rho.mean(dtype=float) * atoms.get_volume() - ne) < 0.002
    z, pos, edge, vec = build_graph_inputs(atoms, "cpu")
    raw = read_vasp_trajectory_frames(rec["outcar"], index="-1")[0]
    np.testing.assert_array_equal(raw["atoms"].numbers, atoms.numbers)
    target = (rho - sad).astype(np.float32).ravel()
    target -= target.mean(dtype=float)
    return SimpleNamespace(
        name=rec["id"], atoms=atoms, shape=rho.shape, ne=ne, z=z, pos=pos, edge=edge,
        vec=vec, cell=torch.tensor(atoms.cell.array, dtype=torch.float32), target=target,
        pct_scale=100 * atoms.get_volume() / ne, forces=torch.as_tensor(raw["forces"]),
    )


@torch.no_grad()
def pairs(model):
    records = [r for r in json.loads(HYD.read_text())
               if r["id"].startswith(("CaH6_", "LaH10_")) and r.get("chgcar")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = {s.name: s for s in pool.map(read_hydride, records)}
    for s in items.values():
        s.mesh = ProbeMesh(s.atoms, s.shape, cutoff=model.decoder.cutoff)
        factors = cell_factors(model.bridge.flow_refiner.hartree, s.pos, s.cell)
        s.factors = tuple(x.cuda() for x in factors)
        for key in ("z", "pos", "edge", "vec", "cell", "forces"):
            setattr(s, key, getattr(s, key).cuda())
        torch.manual_seed(SEED)
        _, even, odd = model.backbone(s.z, s.pos, s.cell, s.edge, s.vec)
        s.features = tuple(x.detach() for x in (*even, *odd))
    split = dict(train=[], val=[])
    audit = {}
    for rec in records:
        s = items[rec["id"]]
        audit[s.name] = dict(chgcar=digest(rec["chgcar"]), split=rec["split"],
                             ref_id=rec["ref_id"], grid=s.shape)
        if rec["ref_id"] is None:
            continue
        ref = items[rec["ref_id"]]
        assert ref.shape == s.shape and ref.ne == s.ne
        np.testing.assert_array_equal(s.atoms.numbers, ref.atoms.numbers)
        np.testing.assert_allclose(s.atoms.cell.array, ref.atoms.cell.array, rtol=0, atol=1e-7)
        df = s.atoms.get_scaled_positions() - ref.atoms.get_scaled_positions()
        u = (df - np.rint(df)) @ ref.atoms.cell.array
        s.u = torch.tensor(u, device="cuda", dtype=torch.float32)
        s.rms = float(np.sqrt(np.square(u).sum() / len(u)))
        assert 0.001 < s.rms < 0.5
        audit[s.name]["rms_A"] = s.rms
        split[rec["split"]].append((s, ref))
    assert len(split["train"]) == 24 and len(split["val"]) == 12
    return split, audit


def replay():
    """Use the original v2.1 train/validation voxel split and uniform draws."""
    records = json.loads((OLD / "probes_manifest.json").read_text())["records"]
    assert len(records) == 1616
    checks = blind_intersection([r["id"] for r in records])
    assert not any(entry["shared_material_ids"] for entry in checks.values())
    allowed = [i for i, r in enumerate(records) if set(r["species"]) not in
               ({"Mg", "B"}, {"H", "S"})]
    idx = np.random.default_rng(SEED).choice(allowed, REPLAY, replace=False)
    with np.load(OLD / "probes.npz", allow_pickle=False) as a:
        data = {k: a[k][idx] for k in ("ids", "indices", "shape", "nval", "pct_scale", "target")}
    assert data["ids"].tolist() == [records[i]["id"] for i in idx]
    dirs = {d.name: d for p in DIRS for d in p.iterdir() if (d / "ready.json").exists()}
    with ThreadPoolExecutor(max_workers=5) as pool:
        samples = list(pool.map(read_sample, [dirs[sid] for sid in data["ids"]]))
    return samples, data, checks


def minibatch(data, spec):
    """Use identical positions for both fields of the paired loss."""
    epoch, seed, pair, replay_cells = spec
    rng = np.random.default_rng(seed)
    size = len(pair[0].target)
    common = rng.integers(size, size=PAIR_VOXELS)
    batch = [*pair, *replay_cells]
    points, sites, vecs, targets, scales, sizes = [], [], [], [], [], []
    a = b = 0
    for j, s in enumerate(batch):
        if j < 2:
            idx = common
            target = s.target[idx]
            scale = s.pct_scale
        else:
            n = AMBIENT_VOXELS if epoch else min(AMBIENT_VOXELS, int(data["nval"][s.i]))
            idx = data["indices"][s.i, epoch, :n]
            target = data["target"][s.i, epoch, :n]
            scale = data["pct_scale"][s.i]
        p, z, v = s.mesh.query_flat_indices(idx)
        points.append(p + a)
        sites.append(z + b)
        vecs.append(v)
        targets.append(target)
        scales.append(scale)
        sizes.append(len(idx))
        a += len(idx)
        b += len(s.z)
    arrays = [np.concatenate(xs) for xs in (points, sites, vecs, targets)]
    return batch, sizes, [*arrays, np.asarray(scales, dtype=np.float32)]


def susceptibility(model, pair, hidden, coeff, ktf):
    """Rebuild the native converged Cartesian field from the packed kernel."""
    hartree = model.bridge.flow_refiner.hartree
    frames = []
    k = 0
    for i, s in enumerate(pair):
        sl = slice(k, k + len(s.z))
        q, p = model.decoder.exact_multipole_moments(coeff[sl], s.z)
        _, e = potentials(response(s.factors, ktf[i]), q, p)
        _, cp = hartree.isolated_self_coefficients(ktf[i])
        frames.append(dict(h_1=hidden[sl], coeff=coeff[sl], dipoles_cart=p, field_cart=e + cp * p))
        k += len(s.z)
    s, ref = pair
    return extract_polar_susceptibility_features(
        *frames, s.u, delta_forces=s.forces - ref.forces
    )


def objective(model, sadl, batch, sizes, arrays):
    args = [torch.as_tensor(x, device="cuda") for x in arrays]
    h = []
    hook = model.bridge.register_forward_hook(lambda mod, inputs, result: h.append(result[0]))
    try:
        c, t, _, residual, _, ktf = packed_forward(model, batch)
    finally:
        hook.remove()
    pred, initial = field(model, c, t, batch, args)
    errors = (pred - args[3]).split(sizes)
    t_errors = (initial - args[3]).split(sizes)
    l1 = torch.stack([x.abs().mean() for x in errors]) * args[4]
    scale = args[4][0]
    response_pct = (errors[0] - errors[1]).abs().mean() * scale
    trial_pct = (t_errors[0] - t_errors[1]).abs().mean() * scale
    polar, endpoints = susceptibility(model, batch[:2], h[0], c, ktf)
    penalty, _ = sadl(polar, endpoints, center=False)
    # Scale the displacement error to a common 0.05 A per-site RMS.
    pair_loss = response_pct * (0.05 / batch[0].rms)
    loss = l1[2:].mean() + 0.06 * l1[:2].mean() + 0.5 * pair_loss + 0.01 * penalty
    measures = torch.stack((loss, l1[2:].mean(), l1[:2].mean(), response_pct, trial_pct,
                            pair_loss, penalty, residual.max())).detach()
    return loss, measures


def run_epoch(model, sadl, dataset, ambient, data, epoch, optimizer, schedule):
    rng = np.random.default_rng(SEED + epoch)
    model.train(bool(epoch))
    model.base.eval()
    pairs_here = dataset["train" if epoch else "val"]
    n = STEPS if epoch else len(pairs_here)
    order = rng.permutation(REPLAY)[:n * BATCH].reshape(n, BATCH)
    selection = np.concatenate([rng.permutation(len(pairs_here)) for _ in range(
        (n + len(pairs_here) - 1) // len(pairs_here))])
    specs = [(epoch, SEED + 1000 * epoch + step, pairs_here[selection[step]],
              [ambient[i] for i in idx]) for step, idx in enumerate(order)]
    rows = []
    with torch.set_grad_enabled(bool(epoch)), ThreadPoolExecutor(max_workers=3) as workers:
        for batch, sizes, arrays in workers.map(partial(minibatch, data), specs):
            optimizer.zero_grad(set_to_none=True)
            loss, row = objective(model, sadl, batch, sizes, arrays)
            if epoch:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.scf_layer.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
            rows.append(row)
    stats = torch.stack(rows).cpu().numpy()
    assert np.isfinite(stats).all() and stats[:, -1].max() < 1e-7
    keys = ("loss", "ambient_pct", "hydride_pct", "delta_pct", "trial_delta_pct",
            "delta_005A_pct", "sadl")
    return dict(zip(keys, stats.mean(0)[:-1].tolist()), max_residual=float(stats[:, -1].max()))


def main():
    if socket.gethostname().startswith("login") or not torch.cuda.is_available():
        raise RuntimeError("Submit using jsub -q gpu")
    if CHECKPOINT.exists():
        raise FileExistsError(CHECKPOINT)
    assert digest(BASE) == PARENT_SHA
    start = time.time()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(replay)
        model = load_eval(BASE, "cuda")
        assert model.decoder.orthogonal and model.decoder.n_shells == 8
        model.scf_layer.requires_grad_(True)
        assert not any(p.requires_grad for p in model.base.parameters())
        dataset, audit = pairs(model)
        print("Paired grids ready", len(audit), time.time() - start)
        ambient, data, checks = future.result()
    static_data(ambient, model, data)
    opt = torch.optim.AdamW(model.scf_layer.parameters(), lr=0.00025, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * STEPS, eta_min=1e-6)
    sadl = SusceptibilitySADLLoss()
    meta = dict(name=NAME, job_id=os.environ.get("JH_JOBID", os.environ.get("LSB_JOBID")),
                seed=SEED, base_sha256=PARENT_SHA, gpu=torch.cuda.get_device_name(0),
                script_sha256=digest(__file__), trial_frozen=True, trial_weight=0,
                decoder_parameters=sum(p.numel() for p in model.decoder.parameters()),
                trainable_scf=sum(p.numel() for p in model.parameters() if p.requires_grad),
                blind_id_checks=checks, ambient_training_ids=data["ids"].tolist(),
                n_train_pairs=24, n_validation_pairs=12, paired_records=audit,
                epochs=EPOCHS, steps_per_epoch=STEPS, lr=0.00025, eta_min=1e-6,
                replay_batch=BATCH, replay_points=AMBIENT_VOXELS, pair_points=PAIR_VOXELS,
                polar_sadl_weight=0.01, response_weight_at_005A=0.5, pair_density_weight=0.06,
                selection="minimum held-out objective over epochs 1 through 32",
                history=[], complete=False)
    print("Setup", time.time() - start, "s", meta["trainable_scf"], "trainable")
    best = np.inf
    for ep in range(EPOCHS + 1):
        def run(i):
            return run_epoch(model, sadl, dataset, ambient, data, i, opt, sched)
        train = run(ep) if ep else None
        val = run(0)
        row = dict(epoch=ep, train=train, validation=val, elapsed_seconds=time.time() - start)
        print(json.dumps(row))
        meta["history"].append(row)
        if ep and val["loss"] < best:
            best = val["loss"]
            model.save_checkpoint(CHECKPOINT, extra=dict(name=NAME, epoch=ep, base_sha256=PARENT_SHA))
            meta.update(best_epoch=ep, checkpoint_sha256=digest(CHECKPOINT))
        write(Path("training.json"), meta)
    restored = load_eval(CHECKPOINT, "cuda")
    check = dataset["val"][0][0].atoms
    meta["native_reload"] = {k: v[1] for k, v in predict_coeff(restored, check).items()}
    assert all(torch.equal(a, b) for a, b in zip(model.base.parameters(), restored.base.parameters()))
    meta.update(complete=True, elapsed_seconds=time.time()-start)
    write(Path("training.json"), meta)
    print("DONE", meta["checkpoint_sha256"])


if __name__ == "__main__":
    main()
