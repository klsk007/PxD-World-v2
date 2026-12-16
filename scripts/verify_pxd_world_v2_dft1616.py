"""Recheck the downloaded checkpoint, evaluation records and band arrays offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


MODES = ("converged", "frozen_trial")
MODELS = ("edengnn", "pxd_dft1616", *MODES)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def mean(seq):
    return float(np.mean(seq))


def verify(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    def digest(name):
        return sha256((root / name).read_bytes()).hexdigest()

    train, probes = read("metrics"), read("probes_manifest")
    assert train["complete"] and train["epochs"] == len(train["history"]) == 16
    assert probes["n_matches"] == train["n_structures"] == 1616
    assert not train["fallback"] and probes["n_elements"] == len(train["elements"]) == 87
    assert train["decoder_parameters"] == train["backbone_trainable"] == 0
    assert digest("probes_manifest.json") == train["probes_manifest_sha256"]
    assert probes["reference_validation"]["bitwise_equal"]
    winner = min(train["history"], key=lambda e: e["val_uniform_pct"])
    assert train["best_epoch"] == winner["epoch"]
    close(train["best_val_uniform_pct"], winner["val_uniform_pct"])
    pt = train["name"] + ".pt"
    ck = torch.load(root / pt, weights_only=True, map_location="cpu")
    assert ck["epoch"] == train["best_epoch"]
    assert ck["config"]["decoder_type"] == "analytical_paw"
    assert set(ck["decoder"]) == {"I", "J", "amplitude", "radius", "sigma"}
    assert all(t.dtype == torch.float64 for t in ck["decoder"].values())
    assert not {"student", "eqv3_finetuned", "standalone_backbone"} & ck.keys()
    assert ck["config"]["eqv3_train_mode"] == "frozen" and ck["config"]["use_odd"]
    assert ck["provenance"]["eqv3_sha256"] == train["backbone_sha256"]
    assert ck["scf_layer"] and ck["bridge"] and ck["config"]["backbone_type"] == "eqv3"
    assert train["checkpoint_sha256"] == digest(pt)
    bench, pert, bands = read("bench500"), read("pert100"), read("bands")
    check = read("precision_check")
    for data in (bench, pert, bands, check):
        assert data["checkpoint_sha256"] == train["checkpoint_sha256"]
    assert bench["evaluator_sha256"] == pert["evaluator_sha256"]
    assert bands["reference_csv_sha256"] == pert["manifest_sha256"]
    assert bench["evaluator_sha256"] == sha256(
        Path(__file__).with_name("eval_pxd_world_v2_dft1616.py").read_bytes()
    ).hexdigest()
    assert bench["n_grids"] == 1156 and pert["n_grids"] == 100
    rows = {r["material_id"]:r for r in bench["cases"]}
    assert len(rows) == len(bench["cases"]) == 578
    assert not rows.keys() & {r["id"] for r in probes["records"]}
    assert len(pert["cases"]) == 100
    repeated = {(item["material_id"], item["arm"]) for item in check["cases"]}
    assert repeated == {(mid, arm) for mid, r in rows.items() for arm in ("pert", "ref")
                        if mid == "mp-1224584" or r[arm]["converged"]["scf_iters"] >= 80
                        or "fp64_retry_after" in r[arm]["converged"]}
    for result in check["cases"]:
        stats = rows[result["material_id"]][result["arm"]]["converged"]
        close(result["abs_difference_pp"], abs(stats["erho_pct"] - result["erho_pct"]))
        assert result["residual_rms"] <= check["tolerance"]
    close(check["max_abs_difference_pp"], max(e["abs_difference_pp"] for e in check["cases"]))
    for r in pert["cases"]:
        assert r == rows[r["material_id"]]
    for suite, arms in ((bench, ("ref", "pert")), (pert, ("pert",))):
        for mode in MODES:
            entries = [r[a][mode] for r in suite["cases"] for a in arms]
            stats = suite["summary"][mode]
            assert len(entries) == stats["n_grids"]
            assert stats["scf_converged_count"] == sum(e["scf_converged"] for e in entries)
            for key, value in stats.items():
                if key.endswith("_max") or key.endswith("_mean"):
                    name, agg = key.rsplit("_", 1)
                    values = [e[name] for e in entries]
                    close(value, max(values) if agg == "max" else mean(values))
    for r in rows.values():
        assert r["checkpoint_sha256"] == train["checkpoint_sha256"]
        for arm in ("ref", "pert"):
            grid = r[arm]
            assert grid["converged"]["scf_converged"] and grid["frozen_trial"]["scf_iters"] == 0
            assert grid["converged"]["scf_residual_rms"] <= 1.00001e-7
            for mode in MODES:
                assert grid[mode]["grid_abs_charge_e"] < 1e-10
                assert grid[mode]["analytic_abs_charge_e"] < 1e-10
                close(r[mode]["unperturbed_pct" if arm == "ref" else "perturbed_pct"],
                      grid[mode]["erho_pct"])
    for name in MODELS:
        for k, v in rows[next(iter(rows))][name].items():
            close(bench["summary"][name][k], mean([r[name][k] for r in rows.values()]))
        values = [r["pert"][name]["pert100_erho_pct"] if name in MODES else r["pert100"][name]
                  for r in pert["cases"]]
        close(pert["summary"][name]["perturbed_pct"], mean(values))
    assert bands["vasp"] == "6.3.2" and bands["icharg"] == 11
    assert bands["n_h_free"] == len(bands["cases"]) == 10
    with np.load(root / "bands_eigenvalues.npz", allow_pickle=False) as arrays:
        for row in bands["cases"]:
            mid = row["material_id"]
            assert "H" not in rows[mid]["elements"]
            for mode in MODES:
                assert rows[mid]["pert"][mode]["chgcar_sha256"] == row["grid_sha256"][mode]
            dft = arrays[mid+"_vasp_scf"]
            mask = dft >= row["efermi_scf_eV"] - 4.0
            assert mask.sum() == row["n_states"]
            i = int(row["nelect"] // 2)

            def gap(e):
                return max(0., float(e[:, i].min() - e[:, i-1].max()))

            close(gap(dft), row["gap_dft_eV"])
            for name, info in row["metrics"].items():
                e = arrays[mid+"_"+name]
                diff = (e-dft)[mask] * 1000
                close(info["mae_band_meV"], mean(abs(diff)))
                close(info["mae_aligned_meV"], mean(abs(diff - mean(diff))))
                close(info["gap_err_meV"], 1000*abs(gap(e)-gap(dft)))
    for name, data in bands["summary"].items():
        for key, agg in data.items():
            close(agg["mean"], mean([r["metrics"][name][key] for r in bands["cases"]]))
    summary = {}
    for model in MODELS:
        stats = bench["summary"][model]
        summary[model] = dict(
            bench578_ref_pct=stats["unperturbed_pct"], bench578_pert_pct=stats["perturbed_pct"],
            redistribution_Ne_pct=stats["redistribution_Ne_pct"],
            pert100_pct=pert["summary"][model]["perturbed_pct"],
            **{key: value["mean"] for key, value in bands["summary"][model].items()},
        )
        if model in MODES:
            for key in ("analytic_abs_charge_e_max", "grid_raw_abs_charge_e_max", "grid_abs_charge_e_max",
                        "total_abs_nelect_error_e_max", "scf_converged_count", "scf_residual_rms_max",
                        "scf_iters_mean", "scf_iters_max", "before_fp64_reprojection_abs_charge_e_max",
                        "max_abs_q_change_e_max", "max_abs_p_change_eA_max"):
                summary[model][key] = stats[key]
    a, b = MODES
    delta = dict(
        density_better_pert578=sum(r[a]["perturbed_pct"] < r[b]["perturbed_pct"] for r in rows.values()),
        density_better_pert100=sum(r["pert"][a]["pert100_erho_pct"] < r["pert"][b]["pert100_erho_pct"]
                                   for r in pert["cases"]),
        bands_better_10=sum(r["metrics"][a]["mae_band_meV"] < r["metrics"][b]["mae_band_meV"]
                            for r in bands["cases"]),
        density_pert578_change_pp=summary[a]["bench578_pert_pct"]-summary[b]["bench578_pert_pct"],
        bands_change_meV=summary[a]["mae_band_meV"]-summary[b]["mae_band_meV"],
    )
    result = dict(
        model=train["name"], sha256=train["checkpoint_sha256"], training_job=train["job_id"],
        elapsed_seconds=train["elapsed_seconds"], elapsed_minutes=train["elapsed_seconds"]/60,
        epoch=train["best_epoch"], val_uniform_pct=train["best_val_uniform_pct"],
        n_train_elements=len(train["elements"]), n_blind_elements=bench["n_elements"],
        n_grid=bench["n_grids"], n_pert=pert["n_grids"], n_band=bands["n_cases"],
        summary=summary, converged_minus_frozen=delta,
        precision_check_grids=check["n_grids"], precision_max_difference_pp=check["max_abs_difference_pp"],
        fp64_retries_in_score=sum("fp64_retry_after" in r[arm]["converged"] for r in rows.values()
                                  for arm in ("ref", "pert")),
        sad_reference_pct=mean([r["ref"]["sad_erho_pct"] for r in rows.values()]),
        sad_perturbed_pct=mean([r["pert"]["sad_erho_pct"] for r in rows.values()]),
        archived_baselines={key:value for key,value in bands["summary"].items() if key.endswith("_archived")},
        file_sha256={name:digest(name) for name in ("metrics.json","probes_manifest.json","bench500.json",
                                                 "pert100.json","bands.json","bands_eigenvalues.npz",
                                                 "precision_check.json",pt)},
    )
    (root/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "benchmarks/pxd_world_v2_dft1616")
    verify(parser.parse_args().directory)
