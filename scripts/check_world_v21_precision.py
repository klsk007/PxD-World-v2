"""Independent FP64 root check of any marginal single-precision blind cells."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from train_pxd_world_v21_dft1616 import NAME, load_eval, build_crystal_graph, solve_variational_scf
from eval_pxd_world_v21_dft1616 import ROOT, load_grid, reconstruct_both, save, sha


@torch.no_grad()
def main():
    checkpoint = Path("runs") / NAME / f"{NAME}.pt"
    model = load_eval(checkpoint, "cuda")
    config = replace(model.scf_layer.config, scf_tol=1e-11)
    checks = []
    expected = sha(checkpoint)
    for path in sorted(Path("density/cases").glob("*.json")):
        rec = json.loads(path.read_text())
        assert rec["checkpoint_sha256"] == expected
        for arm in ("pert", "ref"):
            ref = rec[arm]["converged"]
            if path.stem != "mp-1224584" and not ref.get("fp64_retry_after") and ref["scf_iters"] < 80:
                continue
            mid = path.stem
            folder = ROOT / "bench500/inputs" / mid / arm
            atoms, q, sad, _ = load_grid(folder, tuple(rec["grid_shape"]), rec["nelect"])
            torch.manual_seed(int(hashlib.sha256(f"{mid}/{arm}".encode()).hexdigest()[:8], 16))
            graph = build_crystal_graph(atoms, device=model.dev)
            trial = model.forward_graph(graph, compute_forces=False, scf_max_iters=0, return_functional=True)
            f = trial["scf_functional"]
            fd = type(f)(*(x.double() if x.is_floating_point() else x for x in f))
            wq, wp = model.decoder.moment_weights(graph.z, torch.float64)
            fd = fd._replace(wq=wq, wp=wp)
            fd = fd._replace(drive=fd.project(fd.drive))
            root, diag = solve_variational_scf(fd, config)
            assert diag["scf_converged"]
            trial64 = model.decoder.project_neutral(trial["coeff_trial"].double(), graph.z)
            grids, parity = reconstruct_both(model.decoder, atoms, q.shape, [trial64 + root, trial64])
            delta = grids[0] * atoms.get_volume()
            err = float(100*np.abs(sad.astype(np.float64)*atoms.get_volume() + delta - delta.mean() - q).mean()
                        / rec["nelect"])
            case = dict(material_id=mid, arm=arm, scf_iters=diag["scf_iters"],
                        residual_rms=float(diag["scf_residual_rms"]), erho_pct=err,
                        benchmark_erho_pct=ref["erho_pct"], abs_difference_pp=abs(err-ref["erho_pct"]),
                        parity_max_abs_e_A3=parity, abs_charge_e=abs(float(delta.mean())))
            checks.append(case)
            print(case)
    assert len(checks) >= 2
    save(Path("density/precision_check.json"), dict(
        checkpoint_sha256=sha(checkpoint), n_grids=len(checks), tolerance=config.scf_tol,
        protocol="Repeat the root in FP64 from FP32 trial features with FP64 analytical moments. "
                 "Check mp-1224584, all retries and any cell taking at least 80 iterations.",
        max_abs_difference_pp=max(c["abs_difference_pp"] for c in checks), cases=checks,
    ))


if __name__ == "__main__":
    main()
