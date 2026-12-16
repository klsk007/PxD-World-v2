"""Train and reload the analytical PxD-World v2.1 DFT-1616 checkpoint.

Run prepare_world_v21_probes.py first. The only warm-start tensors read into
this network come from the dual-parity bridge and the frozen OMat24 model.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from ase import Atoms
from ase.data import chemical_symbols
import numpy as np
import torch

from pxd_epc import (AnalyticalPhysicalBasisDecoder, PxDEPCConfig, PxDSCFModel,
                     VariationalSCFConfig, build_crystal_graph, build_paw_radial_basis_from_potcar,
                     solve_variational_scf)
from pxd_epc.backbone import OMAT_SHA256
from pxd_epc.graph import ProbeMesh
from e3nn import o3
from pxd_bridge.density import build_graph_inputs, prepare_atoms
from world_v2_packed import cell_factors, packed_forward

HOME = Path.home()
ROOT = HOME / "running"
X = ROOT / "Gemini_xbridge"
DFT = X / "dft_v211"
DIRS = [ROOT / "pxd_chgcar1544_v210/cache", DFT / "cache_w40", DFT / "cache_lowdim32"]
ALL7 = DFT / "all7_cache_1616"
EQ = ROOT / "eqv3_nep_v1/omat24_gradient.pt"
BRIDGE = DFT / "runs/dft1616_v211_joint/best.pt"
PSEUDO = ROOT / "eden50_eq_20261122/blind1000/pseudo.json"
POT = HOME / "bin/potcar/PBE"
NAME = "PxD-World-v21-PAWBasis-DFT1616"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def make_model():
    mapped = {}
    with tempfile.TemporaryDirectory() as temp:
        for rec in json.loads(PSEUDO.read_text()):
            el, name = rec["element"], rec["pseudo_name"]
            path = POT / name
            if path.is_dir():
                path = path / "POTCAR"
            if not path.is_file():
                continue
            assert el not in mapped and digest(path) == rec["potcar_hash"], el
            mapped[el] = name
            (Path(temp) / ("POTCAR." + el)).symlink_to(path)
        basis = build_paw_radial_basis_from_potcar(temp, n_shells=8, cutoff=4.5, orthogonal=True)
    model = PxDSCFModel(
        config=PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="frozen",
                            flow_steps=1, flow_channels=32, flow_solver="euler",
                            enable_dos_head=False, decoder_type="analytical_paw"),
        scf_config=VariationalSCFConfig(max_scf_iters=100, max_pcg_iters=160,
                                        hidden_dim=96, eta_min=3.0, drive_init_scale=0.01),
        eqv3_checkpoint=EQ, strict_eqv3_sha256=True, device="cuda", physical_basis=basis,
    )
    assert digest(BRIDGE) == "9ca1b78fcc28ed005771e2a715d79635a62d596ccc630d4b17b21bff812ae5d2"
    init = model.load_pxd_bridge_checkpoint(BRIDGE)
    assert not init["loaded_decoder"] and model.scf_layer.physical_basis is model.decoder
    assert sum(p.numel() for p in model.decoder.parameters()) == 0
    model.backbone.requires_grad_(False).eval()
    model.epc_head.requires_grad_(False)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    return model, mapped


def load_eval(checkpoint, device):
    model = PxDSCFModel.from_checkpoint(checkpoint, eqv3_checkpoint=EQ,
                                        strict_eqv3_sha256=True, device=device)
    assert isinstance(model.decoder, AnalyticalPhysicalBasisDecoder)
    assert model.scf_layer.physical_basis is model.decoder
    assert not list(model.decoder.parameters())
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predict_coeff(model, atoms):
    """Reuse the native trial. Retry just the variational root in FP64 if needed."""
    graph = build_crystal_graph(prepare_atoms(atoms), device=model.dev)
    retry = None
    try:
        # Reproduce the same EqV3 edge frames if the FP32 root stalls.
        with torch.random.fork_rng(devices=[model.dev] if model.dev.type == "cuda" else []):
            out = model.forward_graph(graph, compute_forces=False, return_functional=True)
    except RuntimeError as error:
        if not str(error).startswith("SCF did not converge in "):
            raise
        retry = str(error)
        out = model.forward_graph(graph, compute_forces=False, return_functional=True, scf_max_iters=0)
    f = out["scf_functional"]
    frozen = model.scf_layer(f, scf_max_iters=0)
    if retry:
        cfg = model.scf_layer.config
        fd = type(f)(*(x.double() if x.is_floating_point() else x for x in f))
        wq, wp = model.decoder.moment_weights(graph.z, torch.float64)
        fd = fd._replace(wq=wq, wp=wp)
        fd = fd._replace(drive=fd.project(fd.drive))
        delta, diag = solve_variational_scf(fd, replace(cfg, scf_tol=cfg.scf_tol or 1e-7))
        if not diag["scf_converged"]:
            raise RuntimeError(f"FP64 SCF failed after {retry}, residual {diag['scf_residual_rms']}")
        coeff = out["coeff_trial"].double() + delta
        charges, dipoles = fd.moments(coeff)
        out.update(diag, coeff=coeff, charges=charges, dipoles_cart=dipoles)
        print(f"FP64 variational retry {atoms.get_chemical_formula()} after {retry}")
    assert out["scf_converged"] and torch.count_nonzero(frozen["delta_coeff_scf"]) == 0
    answer = {}
    for mode, info, coeff in (("converged", out, out["coeff"]),
                              ("frozen_trial", frozen, out["coeff_trial"])):
        q, p = model.decoder.exact_multipole_moments(coeff, graph.z)
        moment_map = fd if retry and mode == "converged" else f
        qa, pa = moment_map.moments(coeff)
        assert torch.equal(q, qa) and torch.equal(p, pa)
        if mode == "converged":
            assert torch.equal(q, out["charges"]) and torch.equal(p, out["dipoles_cart"])
        # Remove floating-point roundoff in the same analytical projection
        # before doing full-grid quadrature. Record the unrounded error too.
        q0, _ = model.decoder.exact_multipole_moments(coeff.double(), graph.z)
        c = model.decoder.project_neutral(coeff.double(), graph.z)
        q64, p64 = model.decoder.exact_multipole_moments(c, graph.z)
        answer[mode] = (c, dict(
            scf_iters=info["scf_iters"], scf_residual_rms=float(info["scf_residual_rms"]),
            scf_converged=bool(info["scf_converged"]), analytic_abs_charge_e=float(q64.sum().abs()),
            before_fp64_reprojection_abs_charge_e=float(q0.sum().abs()),
            max_abs_q_change_e=float((q64 - q).abs().max()),
            max_abs_p_change_eA=float((p64 - p).abs().max()),
        ))
        if retry and mode == "converged":
            answer[mode][1]["fp64_retry_after"] = retry
    return answer


def read_sample(d):
    with np.load(d / "geometry.npz", allow_pickle=False) as g:
        atoms = prepare_atoms(Atoms(numbers=g["numbers"], positions=g["positions"], cell=g["cell"], pbc=True))
    ck = torch.load(ALL7 / f"{d.name}.pt", map_location="cpu", weights_only=True)
    assert ck["id"] == d.name and ck["eqv3"] == OMAT_SHA256
    z, pos, edge, vec = build_graph_inputs(atoms, "cpu")
    feats = tuple(ck[k][:, j].contiguous() for k in ("x_even", "x_odd") for j in (1, 3, 6))
    assert all(len(x) == len(z) for x in feats)
    return SimpleNamespace(name=d.name, atoms=atoms, z=z, pos=pos, edge=edge, vec=vec,
                           cell=torch.tensor(atoms.cell.array, dtype=torch.float32), features=feats)


def static_data(samples, model, data):
    hartree = model.bridge.flow_refiner.hartree
    for i, s in enumerate(samples):
        s.i = i
        factors = cell_factors(hartree, s.pos, s.cell)
        for key in ("z", "pos", "edge", "vec", "cell"):
            setattr(s, key, getattr(s, key).cuda(non_blocking=True))
        s.features = tuple(x.cuda(non_blocking=True) for x in s.features)
        s.factors = tuple(x.cuda(non_blocking=True) for x in factors)
        s.mesh = ProbeMesh(s.atoms, tuple(data["shape"][i]), cutoff=model.decoder.cutoff)
        n = data["nval"][i]
        s.val = s.mesh.query_flat_indices(data["indices"][i, 0, :n])
        if (i + 1) % 400 == 0:
            print(f"Loaded {i+1} cells and their reciprocal factors")


def probes(batch, data, epoch):
    points, sites, vecs, targets = [], [], [], []
    a = b = 0
    sizes = []
    for s in batch:
        n = 1024 if epoch else int(data["nval"][s.i])
        if epoch:
            pairs = s.mesh.query_flat_indices(data["indices"][s.i, epoch, :n])
        else:
            pairs = s.val
        points.append(pairs[0] + a)
        sites.append(pairs[1] + b)
        vecs.append(pairs[2])
        targets.append(data["target"][s.i, epoch, :n])
        sizes.append(n)
        a += n
        b += len(s.z)
    arrays = [np.concatenate(xs) for xs in (points, sites, vecs, targets)]
    ids = [s.i for s in batch]
    arrays.append(data["pct_scale"][ids].astype(np.float32))
    if epoch:
        arrays.append(data["weights"][ids, epoch-1])
    return sizes, arrays


def stream(samples, data, epoch, batchsize):
    order = data["order"][epoch-1] if epoch else np.arange(len(samples))
    batches = [[samples[i] for i in order[j:j+batchsize]] for j in range(0, len(samples), batchsize)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {}
        for i, batch in enumerate(batches):
            for j in range(i, min(i+4, len(batches))):
                if j not in pending:
                    pending[j] = pool.submit(probes, batches[j], data, epoch)
            sizes, arrays = pending.pop(i).result()
            yield batch, sizes, [torch.as_tensor(x, device="cuda") for x in arrays]


def field(model, coeff, trial, batch, args):
    """Share the probe geometry for both losses. Each column is one mode."""
    z = torch.cat([s.z for s in batch])
    points, sites, vec = args[:3]
    basis = model.decoder
    sigma = basis.sigma[z].to(vec)
    mat = torch.stack([basis.primitive_coefficients(c, z) for c in (coeff, trial)], 1).flatten(1, 2)
    values = mat.new_zeros(len(args[3]), 2)
    for start in range(0, len(points), 131072):
        sl = slice(start, start + 131072)
        atoms = sites[sl]
        d = vec[sl]
        solid = o3.spherical_harmonics(list(range(7)), d, normalize=False, normalization="integral")
        env = basis._envelope(d.square().sum(-1, keepdim=True), sigma[atoms])
        angular = torch.bmm(mat[atoms], solid.unsqueeze(-1)).view(-1, 2, basis.n_shells)
        values.index_add_(0, points[sl], (angular * env[:, None]).sum(-1))
    return values.unbind(1)


def compare_native(model, batch):
    """Check the accelerated solve and implicit gradients against isolated native cells."""
    model.train()
    model.backbone.eval()
    h = model.bridge.flow_refiner.hartree
    weights = [model.scf_layer.drive_site[0].weight, model.bridge.bridge.context[0].weight,
               h.ktf_mlp[-1].weight, model.scf_layer.bond.weight]
    c, t, *_ = packed_forward(model, batch)
    probe = torch.randn_like(c)
    grads = torch.autograd.grad((c * probe).sum(), weights)
    native, trials = [], []
    for s in batch:
        hidden, info = model.bridge(*(x.float() for x in s.features), s.z, s.pos, s.cell,
                                    s.edge, s.vec, physical_basis=model.decoder)
        sc = info["screening"]
        f = model.scf_layer.functional(hidden, info["s_1"], s.z, s.edge, s.vec, s.pos, s.cell, sc, h)
        trials.append(sc["coeff"])
        native.append(sc["coeff"] + model.scf_layer(f)["delta_coeff_scf"])
    ref = torch.cat(native)
    refg = torch.autograd.grad((ref * probe).sum(), weights)
    rel = [float((g-r).norm()/r.norm().clamp_min(1e-6)) for g, r in zip(grads, refg)]
    err = float((ref - c).detach().abs().max())
    terr = float((torch.cat(trials) - t).detach().abs().max())
    check = dict(ids=[s.name for s in batch], max_abs_coeff=err, max_abs_trial=terr, gradient_rel_l2=rel)
    print("Independent-cell check", check)
    assert max(err, terr) < 1e-4
    for grad, target in zip(grads, refg):
        assert (grad-target).norm() < .005 * target.norm() + 1.e-7
    return check

@torch.no_grad()
def validate(model, samples, data):
    model.eval()
    values = []
    for batch, sizes, args in stream(samples, data, 0, 16):
        coeff, trial, _, residual, iters, ktf = packed_forward(model, batch)
        errors = []
        for pred in field(model, coeff, trial, batch, args):
            diff = pred - args[3]
            errors.append(torch.stack([d.abs().mean() for d in diff.split(sizes)]) * args[4])
        values.append(torch.stack((errors[0], residual, ktf, errors[1]), 1))
    stats = torch.cat(values).cpu().numpy()
    assert np.isfinite(stats).all() and stats[:, 1].max() <= 1e-7
    return dict(val_uniform_pct=float(stats[:, 0].mean()), max_val_residual_rms=float(stats[:, 1].max()),
                mean_val_ktf=float(stats[:, 2].mean()), val_trial_pct=float(stats[:, 3].mean()))


def train_epoch(model, samples, data, ep, opt, sched, anchor, params):
    model.train()
    model.backbone.eval()
    t = time.time()
    stats = []
    for step, (batch, sizes, args) in enumerate(stream(samples, data, ep, 8), 1):
        opt.zero_grad(set_to_none=True)
        coeff, trial, reg, residual, iters, _ = packed_forward(model, batch)
        pred, initial = field(model, coeff, trial, batch, args)
        diff = (pred - args[3]).reshape(len(batch), 1024)
        t0, t1 = (initial - args[3]).reshape(len(batch), 1024).chunk(2, 1)
        u, i = diff.chunk(2, 1)
        scale, w = args[4:]
        l1 = 0.5 * scale * (u.abs().mean(1) + (w*i.abs()).mean(1))
        rmse = 0.5 * scale * ((u.square().mean(1)+1e-12).sqrt() + ((w*i.square()).mean(1)+1e-12).sqrt())
        neut = scale * u.mean(1).abs()
        trial_l1 = .5 * scale * (t0.abs().mean(1) + (w*t1.abs()).mean(1))
        loss = (l1 + .12*rmse + .05*neut + .20*trial_l1 + reg).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            base = opt.param_groups[0]
            torch._foreach_lerp_(base["params"], anchor, 1e-2 * base["lr"])
        sched.step()
        stats.append([float(l1.detach().mean()), float(loss.detach()), float(residual.max()), iters, float(trial_l1.detach().mean())])
        if step % 50 == 0 or (ep == 1 and step in (1, 5, 10)):
            print(f"epoch {ep}, {step}/202 in {time.time()-t:.2f}s, mean L1 {np.mean(stats,0)[0]:.6f}%")
    assert len(stats) == 202
    return dict(train_l1_pct=float(np.mean(stats, 0)[0]), train_loss=float(np.mean(stats, 0)[1]),
                max_train_residual_rms=float(np.max(stats, 0)[2]), max_packed_scf_iters=int(np.max(stats, 0)[3]),
                mean_packed_scf_iters=float(np.mean(stats, 0)[3]), trial_l1_pct=float(np.mean(stats, 0)[4]),
                train_seconds=time.time()-t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs")/NAME)
    ap.add_argument("--epochs", default=56, type=int, choices=range(1, 57))
    args = ap.parse_args()
    start = time.time()
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    print("Building fixed PAW basis and frozen OMat24 model")
    model, mapped = make_model()
    print(f"Loaded {len(mapped)} verified POTCARs. Decoder parameters = 0")
    dirs = [sorted(p for p in d.iterdir() if (p / "ready.json").is_file()) for d in DIRS]
    assert list(map(len, dirs)) == [1544, 40, 32]
    dirs = sum(dirs, [])
    with np.load("probes.npz", allow_pickle=False) as archive:
        data = dict(archive)
    assert data["ids"].tolist() == [d.name for d in dirs] and len(set(data["ids"])) == 1616
    print("Reading cached dual-parity features")
    with ThreadPoolExecutor(max_workers=5) as pool:
        samples = list(pool.map(read_sample, dirs))
    elements = sorted({chemical_symbols[int(z)] for s in samples for z in s.z})
    static_data(samples, model, data)
    print(f"{len(elements)} training elements, {time.time()-start:.1f}s setup",
          torch.cuda.memory_allocated()/1e9, "GB allocated")
    first = compare_native(model, [samples[i] for i in (0, 1, 1544, 1584)])
    base, flow, head = [], [], []
    for key, p in model.bridge.named_parameters():
        if p.requires_grad:
            (head if key.startswith("flow_refiner.multipole_head.") else
             flow if key.startswith("flow_refiner.") else base).append(p)
    scf = [p for p in model.scf_layer.parameters() if p.requires_grad]
    groups = [base, flow, scf, head]
    params = sum(groups, [])
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}
    lr = [8e-5, 5e-4, 4e-4, 1.8e-3]
    opt = torch.optim.AdamW([dict(params=group, lr=rate) for group, rate in zip(groups, lr)],
                            weight_decay=0., foreach=True)
    anchor = [p.detach().clone() for p in base]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs*202, eta_min=1e-6)
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / (NAME + ".pt")
    if ckpt.exists():
        raise FileExistsError(f"Use a fresh --out to retain {ckpt}")
    metrics = dict(name=NAME, job_id=os.environ.get("JH_JOBID", os.environ.get("LSB_JOBID")),
                   gpu=torch.cuda.get_device_name(0), backbone_sha256=OMAT_SHA256, base_sha256=digest(BRIDGE),
                   trainable_parameters=dict(zip(("bridge", "flow", "scf", "multipole_head"),
                       [sum(p.numel() for p in g) for g in groups])), decoder_parameters=0,
                   backbone_trainable=0, config=asdict(model.config), scf_config=asdict(model.scf_layer.config),
                   n_structures=1616, subsets=list(map(str, DIRS)), features=str(ALL7),
                   depths=[2, 4, 7], elements=elements, paw_map=mapped,
                   fallback=sorted(set(elements)-mapped.keys()), pseudo_sha256=digest(PSEUDO),
                   probes_manifest_sha256=digest("probes_manifest.json"), seed=42, paired_loss=False,
                   probes=1024, val_fraction=0.02, val_probes_max=2048, val_points=int(data["nval"].sum()),
                   importance_fraction=0.5, epochs=args.epochs, batch_size=8, lr=lr, eta_min=1e-6,
                   anchor_weight=0.01, rmse_weight=0.12, neutrality_weight=0.05, trial_weight=0.20,
                   straight_weight=0.05, ke_weight=1e-3, independent_check_init=first,
                   history=[], complete=False)
    print("Training", metrics["trainable_parameters"], "fallback", metrics["fallback"])
    best = math.inf
    for ep in range(1, args.epochs+1):
        t = time.time()
        train = train_epoch(model, samples, data, ep, opt, sched, anchor, params)
        val = validate(model, samples, data)
        row = dict(epoch=ep, **train, **val, epoch_seconds=time.time()-t)
        metrics["history"].append(row)
        if val["val_uniform_pct"] < best:
            best = val["val_uniform_pct"]
            model.save_checkpoint(ckpt, extra=dict(name=NAME, epoch=ep, val_error_pct=best,
                                  paw_map=mapped, pseudo_sha256=metrics["pseudo_sha256"]))
            metrics.update(best_epoch=ep, best_val_uniform_pct=best, checkpoint_sha256=digest(ckpt))
        metrics.update(elapsed_seconds=time.time()-start)
        print(json.dumps(row), "best", metrics["best_epoch"])
        write(args.out / "metrics.json", metrics)
    model.load_epc_checkpoint(ckpt)
    metrics["independent_check_best"] = compare_native(model, [samples[i] for i in (10, 102, 1555, 1597)])
    model.eval()
    test = predict_coeff(model, samples[0].atoms)
    metrics["reload_native"] = {k:v[1] for k,v in test.items()}
    metrics.update(complete=True, elapsed_seconds=time.time()-start)
    write(args.out / "metrics.json", metrics)
    print("DONE", ckpt, best, metrics["checkpoint_sha256"])


if __name__ == "__main__":
    main()
