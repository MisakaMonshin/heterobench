#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=32
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source deploy/slurm/job_env.sh
setup_job cpu
setup_weights

precision=fp32
# Each thread count starts fresh Python processes for both models.
# Run faster multi-core tiers first by default so slow single-thread sweeps never starve them.
read -r -a thread_list <<< "${HETEROBENCH_CPU_THREADS:-32 16 8 1}"
if (( ${#thread_list[@]} == 0 )); then
    echo 'HETEROBENCH_CPU_THREADS must list at least one positive integer' >&2
    exit 2
fi
for threads in "${thread_list[@]}"; do
    export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS="$threads" TORCH_NUM_THREADS="$threads"
    for model in minilm resnet18; do
        # ResNet-18 uses 224x224. Verify run --help if the CLI changes.
        seq=(--seq-lens 224)
        if [[ $model == minilm ]]; then seq=(--seq-lens 32,128,256); fi
        run_cli run \
            --backend cpu --model "$model" --batches 1,4,16,64 "${seq[@]}" \
            --threads "$threads" --precisions "$precision" --warmup 10 --iters 100 \
            "${weights[@]}" --out "$OUT_DIR/cpu_${model}_${precision}_t${threads}.json"
    done
done
