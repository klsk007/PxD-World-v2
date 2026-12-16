#!/bin/bash
# Run under bash -l from the experiment root. Optional arguments are one
# available GPU host per shard. With no arguments the scheduler chooses one.
set -eo pipefail
name=PxD-World-v21-PAWBasis-DFT1616
ckpt="runs/$name/$name.pt"
"$HOME/running/eqv3_nep_v1/venv/bin/python" - "$ckpt" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
report = json.loads((path.parent / 'metrics.json').read_text())
assert report['complete'] and report['checkpoint_sha256'] == sha256(path.read_bytes()).hexdigest()
assert report['decoder_parameters'] == 0 and report['backbone_trainable'] == 0
print(report['checkpoint_sha256'])
PY
if [ "$#" = 0 ]; then set -- auto; fi
mkdir -p logs
i=0
for host in "$@"; do
    where=()
    if [ "$host" != auto ]; then where=(-m "$host"); fi
    jsub -q gpu -n 8 -gpgpu 1 -R 'span[hosts=1]' "${where[@]}" -J "world21_eval_$i" \
        -o "$PWD/logs/eval_$i.%J.out" -e "$PWD/logs/eval_$i.%J.err" \
        bash "$PWD/scripts/run_pxd_world_v21_dft1616.sh" eval_pxd_world_v21_dft1616.py \
        --checkpoint "$ckpt" --suite all --shards "$#" --shard "$i" </dev/null
    i=$((i+1))
done
