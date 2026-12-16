"""Check the actual v2.0 model, DFT-1616 sampler prefix and all seven cache depths."""
import json
from pathlib import Path

import numpy as np
import torch

from pxd_epc import PxDSCFModel
from pxd_epc.backbone import OMAT_SHA256
from train_pxd_world_v21_dft1616 import ALL7, EQ, digest, write


def main():
    v2 = Path("../pxd_world_v2_dft1616")
    ref = json.loads((v2 / "summary.json").read_text())
    path = v2 / (ref["model"] + ".pt")
    assert digest(path) == ref["sha256"]
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = PxDSCFModel.from_checkpoint(
        path, eqv3_checkpoint=EQ, strict_eqv3_sha256=True, device="cpu"
    ).eval()
    counts = {}
    for how in ("construction", "in_place"):
        if how == "in_place":
            model.load_epc_checkpoint(path)
        assert model.decoder is model.scf_layer.physical_basis
        assert not model.decoder.orthogonal and model.config.n_shells == 3
        assert model.bridge.flow_refiner.multipole_head is None
        for key, mod in (("bridge", model.bridge), ("decoder", model.decoder),
                         ("scf_layer", model.scf_layer), ("epc_head", model.epc_head),
                         ("potcar_ref", model.backbone.potcar_ref)):
            actual = mod.state_dict()
            if key == "scf_layer":
                # SCF aliases the decoder. The checkpoint writes its tables once.
                for name, tensor in state["decoder"].items():
                    assert torch.equal(actual.pop("physical_basis." + name), tensor)
            assert state[key].keys() == actual.keys(), (how, key)
            for name, x in actual.items():
                assert torch.equal(x, state[key][name]), (how, key, name)
            counts[key] = len(actual)
    print("Exact v2.0 reload", counts)
    with np.load(v2 / "probes.npz", allow_pickle=False) as old, np.load("probes.npz", allow_pickle=False) as new:
        ids = old["ids"].tolist()
        for key in old.files:
            a, b = old[key], new[key]
            assert np.array_equal(a, b[tuple(slice(0, n) for n in a.shape)]), key
    print("Bitwise identical first 16 epochs and validation split")
    assert len(ids) == len(set(ids)) == len(list(ALL7.glob("*.pt"))) == 1616
    atoms = 0
    for mid in ids:
        record = torch.load(ALL7 / (mid + ".pt"), map_location="cpu", weights_only=True)
        assert record["id"] == mid and record["eqv3"] == OMAT_SHA256
        n = len(record["x_even"])
        for key, angular in (("x_even", 25), ("x_odd", 24)):
            v = record[key]
            assert v.shape == (n, 7, 128, angular) and v.dtype == torch.bfloat16
            assert torch.isfinite(v).all(), (mid, key)
        atoms += n
    report = dict(v20_sha256=ref["sha256"], backbone_sha256=OMAT_SHA256,
                  strict_constructor_and_in_place_reload=True, matched_tensors=counts,
                  bitwise_same_validation_and_training_prefix_epochs=16,
                  cache_structures=len(ids), cache_total_atoms=atoms, dtype="bfloat16",
                  x_even=["N",7,128,25], x_odd=["N",7,128,24], all_finite=True)
    write(Path("compatibility.json"), report)
    print(report)


if __name__ == "__main__":
    main()
