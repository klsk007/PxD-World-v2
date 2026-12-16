"""Recompute v2.1 paired metrics, radial validation and provenance offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


MODES = ("converged", "frozen_trial")
MODELS = ("edengnn", "pxd_dft1616", *MODES)
REFERENCE = Path(__file__).resolve().parents[1] / "benchmarks/pxd_world_v2_dft1616"


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def mean(seq):
    return float(np.mean(seq))


def verify_radial(ck, old, widths):
    """Integrate all serialized PAW and fallback rows independently of decoder code."""
    d = ck["decoder"]
    assert set(d) == {"I", "J", "mix", "radius", "sigma"}
    assert all(t.dtype == torch.float64 and torch.isfinite(t).all() for t in d.values())
    k = ck["config"]["n_shells"]
    cutoff = float(d["radius"])
    assert ck["config"]["orthogonal_basis"] and k == 8
    assert ck["config"]["basis_cutoff"] == cutoff == 4.5
    # Reconstruct the audited widths from the original checkpoint's PAW anchors.
    sigma = d["sigma"].numpy()
    scale = np.clip((old["decoder"]["sigma"][:, :1].numpy() / 0.65**2)**0.3, 0.82, 1.18)
    close(sigma, scale * np.array(widths[:k]))
    assert tuple(d["mix"].shape) == (119, 7, k, k)
    nodes, weights = np.polynomial.legendre.leggauss(256)
    r = (nodes + 1) * (cutoff / 2)
    dv = r**2 * weights * (cutoff / 2)
    primitive = np.exp(-0.5 * (r[:, None] / sigma[:, None, :])**2)
    primitive *= (1.0 - (r[:, None] / cutoff)**2)**3
    conditions = []
    errors = {}
    for degree in range(7):
        radial = (primitive * r[:, None]**degree) @ d["mix"][:, degree].numpy()
        gram = radial.transpose(0, 2, 1) @ (radial * dv[:, None])
        conditions.extend(np.linalg.cond(gram))
        if degree <= 1:
            key = ("I", "J")[degree]
            numerical = np.einsum("zra,r->za", radial, dv * r**degree)
            numerical *= np.sqrt(4 * np.pi / (2 * degree + 1))
            errors[key] = float(np.max(np.abs(d[key].numpy() - numerical)))
    assert max(conditions) < 1.000001 and max(errors.values()) < 1.e-10
    return dict(n_shells=k, cutoff_A=cutoff, max_radial_gram_condition=float(max(conditions)),
                quadrature_points=len(nodes), max_I_error_e=errors["I"], max_J_error_eA=errors["J"])


def verify_audit(audit, probes):
    rows = {r["id"]: r for r in probes["records"]}
    assert len({r["id"] for r in audit["cases"]}) == len(audit["cases"]) == 20
    assert set(audit["means"]) == {"3", "6", "8", "10", "12"}
    for r in audit["cases"]:
        assert r["species"] == rows[r["id"]]["species"]
        assert r["voxels"] == np.prod(rows[r["id"]]["shape"])
    for k, stats in audit["means"].items():
        for metric, value in stats.items():
            close(value, mean([r["scores"][k][metric] for r in audit["cases"]]))
    return audit["means"]


def grid_summary(rows, mode):
    return dict(
        n_grids=len(rows),
        scf_converged_count=sum(r[mode]["scf_converged"] for r in rows),
        scf_converged_pct=100 * mean([r[mode]["scf_converged"] for r in rows]),
        scf_iters_mean=mean([r[mode]["scf_iters"] for r in rows]),
        scf_iters_max=max(r[mode]["scf_iters"] for r in rows),
        **{k + "_max": max(r[mode][k] for r in rows) for k in (
            "analytic_abs_charge_e", "grid_raw_abs_charge_e", "grid_abs_charge_e",
            "total_abs_nelect_error_e", "scf_residual_rms")},
    )


def verify(root, reference=REFERENCE):
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions enabled")
    assert root.resolve() != reference.resolve()

    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    def digest(name):
        return sha256((root / name).read_bytes()).hexdigest()

    prior = json.loads((reference / "summary.json").read_bytes())

    def locked(name):
        data = (reference / name).read_bytes()
        assert sha256(data).hexdigest() == prior["file_sha256"][name], name
        return json.loads(data)

    train, probes = read("metrics"), read("probes_manifest")
    assert train["complete"] and train["epochs"] == len(train["history"]) > 0
    assert probes["n_matches"] == train["n_structures"] == 1616
    assert list(probes["roots"].values()) == [1544, 40, 32]
    assert not train["fallback"] and probes["n_elements"] == len(train["elements"]) == 87
    assert train["decoder_parameters"] == train["backbone_trainable"] == 0
    assert digest("probes_manifest.json") == train["probes_manifest_sha256"]
    assert probes["reference_validation"]["bitwise_equal"]
    old_probes = locked("probes_manifest.json")
    for key in ("records", "rng_seed", "validation_fraction", "validation_cap", "n_validation"):
        assert probes[key] == old_probes[key], key
    winner = min(train["history"], key=lambda e: e["val_uniform_pct"])
    assert train["best_epoch"] == winner["epoch"]
    close(train["best_val_uniform_pct"], winner["val_uniform_pct"])
    pt = train["name"] + ".pt"
    assert train["checkpoint_sha256"] == digest(pt)
    ck = torch.load(root / pt, weights_only=True, map_location="cpu")
    assert ck["epoch"] == train["best_epoch"]
    assert ck["config"]["decoder_type"] == "analytical_paw"
    assert not {"student", "eqv3_finetuned", "standalone_backbone"} & ck.keys()
    assert ck["config"]["eqv3_train_mode"] == "frozen" and ck["config"]["use_odd"]
    assert ck["provenance"]["eqv3_sha256"] == train["backbone_sha256"]
    assert ck["scf_layer"] and ck["bridge"] and ck["config"]["backbone_type"] == "eqv3"
    old_pt = reference / (prior["model"] + ".pt")
    assert sha256(old_pt.read_bytes()).hexdigest() == prior["sha256"]
    old = torch.load(old_pt, weights_only=True, map_location="cpu")
    compatibility = read("compatibility")
    assert compatibility["v20_sha256"] == prior["sha256"]
    assert compatibility["backbone_sha256"] == train["backbone_sha256"]
    assert compatibility["strict_constructor_and_in_place_reload"]
    assert compatibility["matched_tensors"] == {
        k:len(old[k]) for k in ("bridge", "decoder", "scf_layer", "epc_head", "potcar_ref")
    }
    assert compatibility["cache_structures"] == 1616 and compatibility["all_finite"]
    assert compatibility["bitwise_same_validation_and_training_prefix_epochs"] == old_probes["epochs"]
    assert any("multipole_head." in key for key in ck["bridge"])
    audit = read("audit_cholesky")
    linear = verify_audit(audit, probes)
    radial = verify_radial(ck, old, audit["widths_A"])
    bench, pert, bands = read("bench500"), read("pert100"), read("bands")
    assert train["base_sha256"] == bench["baseline_pxd_dft1616_sha256"]
    check = read("precision_check")
    for data in (bench, pert, bands, check):
        assert data["checkpoint_sha256"] == train["checkpoint_sha256"]
    assert bench["evaluator_sha256"] == pert["evaluator_sha256"]
    assert bands["reference_csv_sha256"] == pert["manifest_sha256"]
    scripts = ["eval_pxd_world_v21_dft1616.py", "eval_pxd_world_v2_dft1616.py"]
    code = b"".join(Path(__file__).with_name(name).read_bytes() for name in scripts)
    assert bench["evaluator_sha256"] == sha256(code).hexdigest()
    for suite in (bench, pert):
        locked_suite = locked(suite["suite"] + ".json")
        assert suite["manifest_sha256"] == locked_suite["manifest_sha256"]
        assert suite["baseline_pxd_dft1616_sha256"] == locked_suite["baseline_pxd_dft1616_sha256"]
        for row, original in zip(suite["cases"], locked_suite["cases"], strict=True):
            assert row["evaluator_sha256"] == suite["evaluator_sha256"]
            for key in ("material_id", "arm", "elements", "grid_shape", "nelect", "edengnn", "pxd_dft1616"):
                assert row[key] == original[key], (row["material_id"], key)
            assert row.get("pert100") == original.get("pert100")
        assert suite["native_parity_max_abs_e_A3"] < 1e-10
    old_bands = locked("bands.json")
    for row, original in zip(bands["cases"], old_bands["cases"], strict=True):
        for key in ("material_id", "atomic_occupancies_sha256", "input_sha256", "n_states"):
            assert row[key] == original[key]
        for key in ("grid_sha256", "eigenval_sha256", "metrics"):
            for name, value in original[key].items():
                if name not in MODES:
                    assert row[key][name] == value, (row["material_id"], name, key)
    assert bench["n_grids"] == 1156 and pert["n_grids"] == 100
    rows = {r["material_id"]:r for r in bench["cases"]}
    assert len(rows) == len(bench["cases"]) == 578
    assert not rows.keys() & {r["id"] for r in probes["records"]}
    assert len(pert["cases"]) == 100
    assert check["n_grids"] == len(check["cases"]) and check["tolerance"] == 1e-11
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
                close(info["mean_shift_meV"], mean(diff))
                close(info["gap_eV"], gap(e))
                close(info["gap_err_meV"], 1000*abs(gap(e)-gap(dft)))
    for name, data in bands["summary"].items():
        for key, agg in data.items():
            close(agg["mean"], mean([r["metrics"][name][key] for r in bands["cases"]]))
    summaries = {
        "bench578_ref": [r["ref"] for r in bench["cases"]],
        "bench578_pert": [r["pert"] for r in bench["cases"]],
        "pert100": [r["pert"] for r in pert["cases"]],
    }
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
    comparisons = {}
    for baseline in ("edengnn", "pxd_dft1616"):
        comparisons[baseline] = dict(
            density_better_pert578=sum(r[a]["perturbed_pct"] < r[baseline]["perturbed_pct"]
                                       for r in rows.values()),
            density_better_pert100=sum(r["pert"][a]["pert100_erho_pct"] < r["pert100"][baseline]
                                       for r in pert["cases"]),
            density_relative_reduction_pct=100 * (
                1 - summary[a]["bench578_pert_pct"] / summary[baseline]["bench578_pert_pct"]
            ),
            aligned_bands_better_10=sum(r["metrics"][a]["mae_aligned_meV"]
                                        < r["metrics"][baseline]["mae_aligned_meV"]
                                        for r in bands["cases"]),
            raw_bands_better_10=sum(r["metrics"][a]["mae_band_meV"] < r["metrics"][baseline]["mae_band_meV"]
                                    for r in bands["cases"]),
        )
    delta = dict(
        density_better_pert578=sum(r[a]["perturbed_pct"] < r[b]["perturbed_pct"] for r in rows.values()),
        density_better_pert100=sum(r["pert"][a]["pert100_erho_pct"] < r["pert"][b]["pert100_erho_pct"]
                                   for r in pert["cases"]),
        bands_better_10=sum(r["metrics"][a]["mae_band_meV"] < r["metrics"][b]["mae_band_meV"]
                            for r in bands["cases"]),
        density_pert578_change_pp=summary[a]["bench578_pert_pct"]-summary[b]["bench578_pert_pct"],
        bands_change_meV=summary[a]["mae_band_meV"]-summary[b]["mae_band_meV"],
        aligned_bands_change_meV=summary[a]["mae_aligned_meV"]-summary[b]["mae_aligned_meV"],
        aligned_bands_better_10=sum(r["metrics"][a]["mae_aligned_meV"] < r["metrics"][b]["mae_aligned_meV"]
                                    for r in bands["cases"]),
    )
    result = dict(
        model=train["name"], sha256=train["checkpoint_sha256"], training_job=train["job_id"],
        elapsed_seconds=train["elapsed_seconds"], elapsed_minutes=train["elapsed_seconds"]/60,
        epoch=train["best_epoch"], epochs=train["epochs"], val_uniform_pct=train["best_val_uniform_pct"],
        trainable_parameters=train["trainable_parameters"], decoder_parameters=train["decoder_parameters"],
        backbone_trainable=train["backbone_trainable"], depths=train["depths"], warm_start_sha256=train["base_sha256"],
        projection_audit_pct=linear, basis=radial, compatibility=compatibility,
        grid_diagnostics={suite: {name: grid_summary(entries, name) for name in MODES}
                          for suite, entries in summaries.items()},
        native_parity_max_abs_e_A3=bench["native_parity_max_abs_e_A3"],
        v20_reference=dict(checkpoint_sha256=prior["sha256"], converged=prior["summary"]["converged"]),
        density_goal_met=(summary[a]["bench578_pert_pct"] < 0.65),
        beats_edengnn_on_pert578=(summary[a]["bench578_pert_pct"] < summary["edengnn"]["bench578_pert_pct"]),
        beats_edengnn_on_aligned_bands=(summary[a]["mae_aligned_meV"] < summary["edengnn"]["mae_aligned_meV"]),
        n_train_elements=len(train["elements"]), n_blind_elements=bench["n_elements"],
        n_grid=bench["n_grids"], n_pert=pert["n_grids"], n_band=bands["n_cases"],
        summary=summary, converged_minus_frozen=delta, converged_vs_baselines=comparisons,
        precision_check_grids=check["n_grids"], precision_max_difference_pp=check["max_abs_difference_pp"],
        fp64_retries_in_score=sum("fp64_retry_after" in r[arm]["converged"] for r in rows.values()
                                  for arm in ("ref", "pert")),
        sad_reference_pct=mean([r["ref"]["sad_erho_pct"] for r in rows.values()]),
        sad_perturbed_pct=mean([r["pert"]["sad_erho_pct"] for r in rows.values()]),
        archived_baselines={key:value for key,value in bands["summary"].items() if key.endswith("_archived")},
        file_sha256={name:digest(name) for name in ("metrics.json","probes_manifest.json","bench500.json",
                                                 "pert100.json","bands.json","bands_eigenvalues.npz",
                                                 "precision_check.json","audit_cholesky.json","compatibility.json",pt)},
    )
    if (root / "bands_reuse.json").is_file():
        info = read("bands_reuse")
        assert info["bands_sha256"] == prior["file_sha256"]["bands.json"]
        assert info["cases"] == [r["material_id"] for r in bands["cases"]]
        result["bands_reuse"] = info
        result["file_sha256"]["bands_reuse.json"] = digest("bands_reuse.json")
    (root / "summary.json").write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "benchmarks/pxd_world_v21_dft1616")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="Verified v2.0 benchmark directory")
    args = parser.parse_args()
    verify(args.directory, args.reference)
