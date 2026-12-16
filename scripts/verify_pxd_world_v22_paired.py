"""Independently verify saved v2.2 weights, training selection and blind results."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
PARENT = ROOT / "pxd_world_v21_dft1616"
RUN = ROOT / "pxd_world_v22_supercond"


def verify_weights(path):
    train = json.loads((path / "training.json").read_text())
    assert train["complete"] and train["trial_frozen"] and train["trial_weight"] == 0
    assert train["decoder_parameters"] == 0 and train["trainable_scf"] > 0
    assert train["native_reload"]["converged"]["scf_converged"]
    assert all(not test["shared_material_ids"] for test in train["blind_id_checks"].values())
    assert train["script_sha256"] == sha256(
        Path(__file__).with_name("train_pxd_world_v22_paired.py").read_bytes()
    ).hexdigest()
    old = PARENT / "PxD-World-v21-PAWBasis-DFT1616.pt"
    new = path / (train["name"] + ".pt")
    assert train["base_sha256"] == sha256(old.read_bytes()).hexdigest()
    assert train["checkpoint_sha256"] == sha256(new.read_bytes()).hexdigest()
    base, paired = [torch.load(p, map_location="cpu", weights_only=True) for p in (old, new)]
    assert base["config"] == paired["config"] and base["scf_config"] == paired["scf_config"]
    assert paired["base_sha256"] == train["base_sha256"]
    assert paired["config"]["n_shells"] == 8 and paired["config"]["orthogonal_basis"]
    assert paired["config"]["decoder_type"] == "analytical_paw"
    for name in ("bridge", "epc_head", "decoder", "potcar_ref"):
        assert base[name].keys() == paired[name].keys()
        assert all(torch.equal(v, paired[name][k]) for k, v in base[name].items())
    assert base["scf_layer"].keys() == paired["scf_layer"].keys()
    changed = [k for k, v in base["scf_layer"].items() if not torch.equal(v, paired["scf_layer"][k])]
    assert changed and all(torch.isfinite(x).all() for x in paired["scf_layer"].values())

    audit = train["paired_records"]
    pairs = {k: v for k, v in audit.items() if v["ref_id"] is not None}
    assert all(k.startswith(("CaH6_", "LaH10_")) for k in audit)
    assert len(pairs) == 36 and sum(rec["split"] == "train" for rec in pairs.values()) == 24
    assert len({x["chgcar"] for x in audit.values()}) == len(audit)
    for k, rec in pairs.items():
        ref = audit[rec["ref_id"]]
        assert ref["ref_id"] is None and ref["grid"] == rec["grid"]
        assert k.startswith(rec["ref_id"].removesuffix("ref")) and rec["rms_A"] > 0
    history = train["history"]
    assert [r["epoch"] for r in history] == list(range(train["epochs"] + 1))
    best = min(history[1:], key=lambda r: r["validation"]["loss"])
    assert best["epoch"] == paired["epoch"] == train["best_epoch"]
    assert max(r["train"]["max_residual"] for r in history[1:]) <= 1e-7
    assert max(r["train"]["sadl"] for r in history[1:]) > 0
    assert len(set(train["ambient_training_ids"])) == 512
    return train, dict(n_changed_scf_tensors=len(changed), best_epoch=best["epoch"],
                       checkpoint_sha256=train["checkpoint_sha256"],
                       v21_validation=history[0]["validation"], v22_validation=best["validation"])


def verify_density(path, train, suite):
    data = json.loads((path / (suite + ".json")).read_text())
    base = json.loads((PARENT / (suite + ".json")).read_text())
    records = data["cases"]
    ids = {r["material_id"] for r in records}
    expected = 578 if suite == "bench500" else 100
    assert len(records) == len(ids) == data["n_materials"] == expected
    assert ids == {r["material_id"] for r in base["cases"]}
    assert not ids.intersection(train["ambient_training_ids"])
    assert base["manifest_sha256"] == data["manifest_sha256"]
    assert base["evaluator_sha256"] == data["evaluator_sha256"]
    assert data["checkpoint_sha256"] == train["checkpoint_sha256"]
    assert data["native_parity_max_abs_e_A3"] < 1e-10
    assert all(r["checkpoint_sha256"] == train["checkpoint_sha256"] for r in records)
    frames = ("ref", "pert") if suite == "bench500" else ("pert",)
    summary = {}
    for mode in ("converged", "frozen_trial"):
        summary[mode] = {}
        for arm in frames:
            key = "erho_pct" if suite == "bench500" else "pert100_erho_pct"
            samples = [r[arm][mode] for r in records]
            assert all(s["scf_converged"] == (mode == "converged") for s in samples)
            assert all(s["grid_abs_charge_e"] < 1e-10 for s in samples)
            if mode == "converged":
                assert all(s["scf_residual_rms"] <= 1e-7 for s in samples)
            result = float(np.mean([s[key] for s in samples]))
            label = "unperturbed_pct" if arm == "ref" else "perturbed_pct"
            np.testing.assert_allclose(result, data["summary"][mode][label], rtol=0, atol=1e-12)
            summary[mode][label] = result
        if suite == "bench500":
            for key in ("redistribution_Ne_pct", "redistribution_rel_pct"):
                result = float(np.mean([r[mode][key] for r in records]))
                np.testing.assert_allclose(result, data["summary"][mode][key], rtol=0, atol=1e-12)
                summary[mode][key] = result
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=RUN)
    parser.add_argument("--weights-only", action="store_true")
    args = parser.parse_args()
    train, checks = verify_weights(args.path)
    if not args.weights_only:
        for suite in ("bench500", "pert100"):
            checks[suite] = verify_density(args.path, train, suite)
    print(json.dumps(checks, indent=2, allow_nan=False))
