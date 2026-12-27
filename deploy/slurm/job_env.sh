#!/usr/bin/env bash
# Source from the submission directory. Slurm spools job scripts elsewhere.
setup_job() {
    local modules activate image='' exec_help
    case "$1" in
        dcu)
            modules=${HETEROBENCH_DCU_MODULES:-${HETEROBENCH_TORCH_MODULE:-}}
            activate=${HETEROBENCH_DCU_VENV_ACTIVATE:-}
            python_bin=${HETEROBENCH_DCU_PYTHON_BIN:-${HETEROBENCH_PYTHON_BIN:-python3}}
            image=${HETEROBENCH_DCU_CONTAINER_IMAGE:-}
            ;;
        cpu)
            modules=${HETEROBENCH_CPU_MODULES:-${HETEROBENCH_TORCH_MODULE:-}}
            activate=${HETEROBENCH_CPU_VENV_ACTIVATE:-}
            python_bin=${HETEROBENCH_CPU_PYTHON_BIN:-${HETEROBENCH_PYTHON_BIN:-python3}}
            ;;
        *) return 2 ;;
    esac
    if [[ -n $modules ]]; then
        local -a module_names
        read -r -a module_names <<< "$modules"
        if (( ${#module_names[@]} > 0 )); then
            type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
            if ! type module >/dev/null 2>&1; then
                echo 'Modules requested but the module command is unavailable' >&2
                return 1
            fi
            module load "${module_names[@]}"
        fi
    fi
    if [[ -n $activate ]]; then
        source "$activate"
    fi
    launcher=()
    if [[ -n $image ]]; then
        if command -v apptainer >/dev/null; then
            launcher=(apptainer exec --rocm)
        elif command -v singularity >/dev/null; then
            launcher=(singularity exec)
            exec_help=$(singularity exec --help 2>&1) || exec_help=''
            if [[ $exec_help == *--rocm* ]]; then
                launcher+=(--rocm)
            else
                echo 'Singularity does not advertise --rocm. Relying on site GPU configuration.' >&2
            fi
        else
            echo 'DCU image requires Apptainer or Singularity' >&2
            return 1
        fi
        launcher+=(--bind "$PWD:$PWD" --pwd "$PWD" "$image")
    fi
    OUT_DIR="results/raw/${SLURM_JOB_ID:?submit with sbatch}"
    mkdir -p "$OUT_DIR"
}

run_cli() {
    set -- PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$python_bin" -B -m heterobench.cli "$@"
    if (( ${#launcher[@]} > 0 )); then
        "${launcher[@]}" env "$@"
    else
        env "$@"
    fi
}

setup_weights() {
    source_kind=${HETEROBENCH_WEIGHTS_SOURCE:-synthetic}
    weights=(--weights-source "$source_kind")
    case "$source_kind" in
        synthetic) ;;
        local)
            WEIGHTS_DIR=${HETEROBENCH_WEIGHTS_DIR:-weights}
            [[ -d "$WEIGHTS_DIR" ]] || { echo 'Missing weights directory' >&2; exit 1; }
            weights+=(--weights-path "$WEIGHTS_DIR")
            ;;
        *) echo 'Expected synthetic or local' >&2; exit 2 ;;
    esac
}
