#!/bin/bash
# Run from the same fresh v22/train directory after successful training.
set -eo pipefail
cd "$HOME/running/PxD_EPC/v22/train"
"$HOME/running/eqv3_nep_v1/venv/bin/python" - <<'PY'
from hashlib import sha256
import json
from pathlib import Path

report = json.loads(Path("training.json").read_text())
path = Path(report["name"] + ".pt")
assert report["complete"] and report["native_reload"]["converged"]["scf_converged"]
assert report["trial_frozen"] and report["decoder_parameters"] == 0
assert sha256(path.read_bytes()).hexdigest() == report["checkpoint_sha256"]
print(path, report["checkpoint_sha256"])
PY
mkdir -p logs
shards="${1:-5}"
for (( i=0; i<shards; i++ )); do
    jsub -q gpu -n 8 -gpgpu 1 -R 'span[hosts=1]' -J "v22_eval_$i" \
        -o "$PWD/logs/eval_$i.%J.out" -e "$PWD/logs/eval_$i.%J.err" \
        bash "$PWD/run_pxd_world_v22_paired.sh" eval --suite all --shards "$shards" --shard "$i" </dev/null
done
