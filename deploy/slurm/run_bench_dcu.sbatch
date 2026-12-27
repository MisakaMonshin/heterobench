#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source deploy/slurm/job_env.sh
setup_job dcu
setup_weights

# One 16 GB DCU. Finish both eager FP32 baselines before optional FP16.
threads=1
precisions=(fp32)
if [[ ${HETEROBENCH_EXTRA_PRECISION:-} == fp16 ]]; then precisions+=(fp16); fi
for precision in "${precisions[@]}"; do
    for model in minilm resnet18; do
        # ResNet-18 uses 224x224. Verify run --help if the CLI changes.
        seq=(--seq-lens 224)
        if [[ $model == minilm ]]; then seq=(--seq-lens 32,128,256); fi
        run_cli run \
            --backend dcu --model "$model" --batches 1,4,16,64 "${seq[@]}" \
            --threads "$threads" --precisions "$precision" --warmup 10 --iters 100 \
            "${weights[@]}" --out "$OUT_DIR/dcu_${model}_${precision}_t${threads}.json"
    done
done
