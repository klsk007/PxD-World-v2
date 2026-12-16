#!/bin/bash
# Use jsub -q gpu -n 8 -gpgpu 1 -R 'span[hosts=1]' from PxD_EPC/v22/train.
set -eo pipefail
source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
cd "$HOME/running/PxD_EPC/v22/train"
old="$HOME/running/PxD_EPC/pxd_world_v21_dft1616"
X="$HOME/running/Gemini_xbridge"
EQ="$HOME/running/eqv3_nep_v1"
export PYTHONPATH="$old/src:$old/scripts:$X/release_v211check/wheel_test:$HOME/running/pxd_v1check.6bgbpd5y/native:$EQ/src_repo/src:$EQ/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$X:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
echo "Host $(hostname) on $(date)"
case "${1:-train}" in
    train)
        exec "$EQ/venv/bin/python" -u train_pxd_world_v22_paired.py ;;
    eval)
        shift
        exec "$EQ/venv/bin/python" -u "$old/scripts/eval_pxd_world_v21_dft1616.py" \
            --checkpoint PxD-World-v22-Paired-SADL.pt --out-dir . "$@" ;;
    *) exit 2 ;;
esac
