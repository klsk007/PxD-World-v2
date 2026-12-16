#!/bin/bash
# Run via bash -l on hpc-cluster from the experiment root.
set -eo pipefail
py=/path/to/hpc_home/running/eqv3_nep_v1/venv/bin/python
script="$(realpath "$0")"
driver="$(dirname "$script")/world_v21_bands.py"

if [[ ${1:-} == worker ]]; then
    cd "$2"
    source /etc/profile.d/modules.sh
    module load mkl mpi vasp.6.3.2_intel
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 I_MPI_PIN=0
    exec "$py" -u "$driver" "$3" "$4"
fi

phase=${1:?specify reuse, baselines or world}
if [[ $phase == reuse ]]; then
    exec "$py" "$driver" reuse
fi
[[ $phase == baselines || $phase == world ]] || exit 2
[[ $phase != world || -s grids/ready.json ]] || { echo "Waiting for grids/ready.json"; exit 1; }
mkdir -p logs bands
shift
if (( $# == 0 )); then
    read -ra mids <<< "$("$py" "$driver" ids)"
else
    mids=("$@")
fi
active=$(jjobs -w 2>/dev/null | awk '{print $7}' || true)
placement=()
if [[ -n ${PXD_VASP_HOSTS:-} ]]; then
    placement=(-m "$PXD_VASP_HOSTS")
fi
for mid in "${mids[@]}"; do
    name="wv21_${phase}_${mid}"
    if [[ $phase == baselines ]]; then
        [[ ! -f "bands/$mid/pxd_dft1616/complete.json" ]] || continue
    else
        [[ -s "bands/$mid/atomic/complete.json" ]] || { echo "Missing atomic occupancies for $mid"; exit 1; }
        [[ ! -f "bands/$mid/frozen_trial/complete.json" ]] || continue
    fi
    if grep -Fxq "$name" <<< "$active"; then continue; fi
    echo "$name"
    jsub -q normal -n 8 -R 'span[hosts=1]' "${placement[@]}" -J "$name" \
        -o "logs/$name.%J.out" -e "logs/$name.%J.err" \
        bash "$script" worker "$PWD" "$phase" "$mid" </dev/null
done
