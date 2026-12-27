#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source deploy/slurm/job_env.sh
setup_job dcu
run_cli probe --out "$OUT_DIR/probe_dcu.json"
