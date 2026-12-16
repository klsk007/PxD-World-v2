#!/bin/bash
#JSUB -q gpu
#JSUB -n 8
#JSUB -gpgpu 1
#JSUB -J world21_paw
#JSUB -R "span[hosts=1]"
#JSUB -o /path/to/hpc_home/running/PxD_EPC/pxd_world_v21_dft1616/logs/train.%J.out
#JSUB -e /path/to/hpc_home/running/PxD_EPC/pxd_world_v21_dft1616/logs/train.%J.err
set -eo pipefail
source "$HOME/running/UniversalModel_al_eden_20261120/activate.sh"
cd /path/to/hpc_home/running/PxD_EPC/pxd_world_v21_dft1616
X="$HOME/running/Gemini_xbridge"
EQ="$HOME/running/eqv3_nep_v1"
export PYTHONPATH="$PWD/src:$PWD/scripts:$X/release_v211check/wheel_test:$HOME/running/pxd_v1check.6bgbpd5y/native:$EQ/src_repo/src:$EQ/src_repo:$HOME/running/eden50_eq_20261122/tmd_eqv3_bridge/eden50_fullval:$X:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "Host $(hostname) on $(date)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
script="${1:-train_pxd_world_v21_dft1616.py}"
if [ "$#" -gt 0 ]; then shift; fi
exec "$EQ/venv/bin/python" -u "$PWD/scripts/$script" "$@"
