#!/usr/bin/env bash
set -euo pipefail
export MSYS2_ARG_CONV_EXCL="*"
umask 077
cd "$(dirname "$0")/../.."
if [[ -f deploy/slurm/.env.local ]]; then source deploy/slurm/.env.local; fi
export LC_ALL=C

fail() { echo "$*" >&2; exit 2; }
mode=--dry-run
case "${1:-}" in
    --dry-run|--submit) mode=$1; shift ;;
    pull) mode=pull ;;
esac
(( $# <= 1 )) || fail 'Usage: [--dry-run|--submit] [probe_dcu|probe_cpu|probe|dcu|cpu32|bench] or pull'
target=${1:-probe}
case "$target" in
    probe_dcu|dcu) sides=(DCU) ;;
    probe_cpu|cpu32) sides=(CPU) ;;
    probe|bench|pull) sides=(DCU CPU) ;;
    *) fail 'Unknown target' ;;
esac
if [[ $target == pull && $mode == --submit ]]; then fail 'Use pull without --submit'; fi

# Resolve per-side overrides without evaluating any setting as shell code.
configure() {
    local side=$1
    local alias_key=HETEROBENCH_${side}_SSH_ALIAS dir_key=HETEROBENCH_${side}_REMOTE_DIR
    local account_key=HETEROBENCH_${side}_SLURM_ACCOUNT part_key=HETEROBENCH_${side}_PARTITION
    host=${!alias_key:-${HETEROBENCH_SSH_ALIAS:-}}
    dest=${!dir_key:-${HETEROBENCH_REMOTE_DIR:-}}
    account=${!account_key:-${HETEROBENCH_SLURM_ACCOUNT:-}}
    partition=${!part_key:-}
    options=()
    if [[ $side == DCU ]]; then
        job=bench_dcu
        gres=${HETEROBENCH_DCU_GRES:-dcu:1}
        [[ $gres =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(:[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?:[1-9][0-9]*$ ]] ||
            fail 'Invalid GRES, expected name[:type]:positive-count'
        options+=("--gres=$gres")
    else
        job=bench_cpu32
        if [[ -n ${HETEROBENCH_CPU_HINT:-} ]]; then
            [[ $HETEROBENCH_CPU_HINT =~ ^[a-zA-Z][a-zA-Z0-9_-]*$ ]] || fail 'Invalid CPU hint'
            options+=("--hint=$HETEROBENCH_CPU_HINT")
        fi
        if [[ -n ${HETEROBENCH_CPU_THREADS:-} ]]; then
            [[ $HETEROBENCH_CPU_THREADS =~ ^[1-9][0-9]*([[:space:]]+[1-9][0-9]*)*$ ]] ||
                fail 'Invalid CPU threads, expected space-separated positive integers'
        fi
    fi
    if [[ $target == probe* ]]; then job=probe_${side,,}; fi
    if [[ -n $host && ! $host =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]]; then fail "Invalid $side SSH alias"; fi
    if [[ -n $dest ]]; then
        [[ $dest =~ ^/[a-zA-Z0-9_./-]+$ && $dest != *//* && /$dest/ != */../* && /$dest/ != */./* ]] ||
            fail "Invalid $side absolute remote path"
    fi
    if [[ $target != pull ]]; then
        [[ -n $host && -n $dest ]] || fail "Set $alias_key and $dir_key"
        [[ -n $account && -n $partition ]] || fail "Set $account_key and $part_key"
    fi
}

push_code() {
    local excludes=(--exclude='.env*' --exclude=.git --exclude=weights --exclude=results
        --exclude=__pycache__ --exclude='*.pyc' --exclude='*.out' --exclude='*.err' --exclude='*.log')
    local files=(src/heterobench/*.py deploy/slurm/*.sh deploy/slurm/*.sbatch)
    local file
    for file in "${files[@]}"; do
        [[ -f $file && ! -L $file ]] || fail 'Expected regular source files'
    done
    ssh "$host" "umask 077 && mkdir -p '$dest'"
    if command -v rsync >/dev/null; then
        rsync -rtR "${excludes[@]}" "${files[@]}" "$host:$dest/"
    else
        tar -czf - "${excludes[@]}" "${files[@]}" |
            ssh "$host" "umask 077 && tar -xzf - -C '$dest'"
    fi
}

pull_json() {
    local local_dir="results/raw/${1,,}"
    if [[ -z $host || -z $dest ]]; then
        echo "Skipping $1 pull (SSH alias or remote directory not configured)"
        return
    fi
    echo "Pulling $1 JSON files into $local_dir/"
    if [[ $mode == --dry-run ]]; then return; fi
    mkdir -p "$local_dir"
    if command -v rsync >/dev/null; then
        rsync -rtm --include='*/' --include='*.json' --exclude='*' \
            "$host:$dest/results/raw/" "$local_dir/"
    else
        local first
        first=$(ssh "$host" "if [ -d '$dest/results/raw' ]; then
            cd '$dest/results/raw' && find . -type f -name '*.json' -print -quit
        fi")
        if [[ -z $first ]]; then
            echo "No JSON files yet for $1 in remote results/raw"
            return 0
        fi
        ssh "$host" "cd '$dest/results/raw' && find . -type f -name '*.json' -print0 | tar -czf - --null -T -" |
            tar -xzf - -C "$local_dir"
    fi
}

submit_plan() {
    local side=$1 key
    local keys=(WEIGHTS_SOURCE WEIGHTS_DIR EXTRA_PRECISION TORCH_MODULE PYTHON_BIN
        "${side}_MODULES" "${side}_VENV_ACTIVATE" "${side}_PYTHON_BIN")
    if [[ $side == DCU ]]; then keys+=(DCU_CONTAINER_IMAGE); fi
    if [[ $side == CPU ]]; then keys+=(CPU_THREADS); fi
    printf 'set -euo pipefail\numask 077\ncd %q\n' "$dest"
    for key in "${keys[@]}"; do
        key=HETEROBENCH_$key
        if [[ -n ${!key:-} ]]; then
            printf 'export %s=%q\n' "$key" "${!key}"
        fi
    done
    printf '%q ' sbatch --export=ALL "--account=$account" "--partition=$partition"
    if (( ${#options[@]} > 0 )); then printf '%q ' "${options[@]}"; fi
    printf '%q' "deploy/slurm/run_$job.sbatch"
    printf '\n'
}

# Check both sides before the first transfer or submission.
for side in "${sides[@]}"; do configure "$side"; done
for side in "${sides[@]}"; do
    configure "$side"
    if [[ $target == pull ]]; then
        pull_json "$side"
    elif [[ $mode == --submit ]]; then
        push_code
        submit_plan "$side" | ssh "$host" 'bash -s'
    else
        printf 'Dry run (%s) sbatch --account=<set> --partition=<set> ' "$side"
        if (( ${#options[@]} > 0 )); then printf '%s ' "${options[@]}"; fi
        echo "deploy/slurm/run_$job.sbatch"
    fi
done
