# CPU and DCU cluster quickstart

Run the commands below from the checkout root in Bash 4+ (including Git Bash on Windows). Keep SSH connection details, credentials and private scheduler settings outside this repository. The helper uses existing SSH aliases. It never needs a host address, port or login name in a script.

## Configure two independent clusters

Use `deploy/slurm/.env.example` as a template for a trusted Bash file **outside the checkout**. Export its settings in the calling shell. For example, set `HETEROBENCH_SETTINGS` to that file's path and run

```bash
set -a
source "$HETEROBENCH_SETTINGS"
set +a
```

The helper also recognizes a legacy settings file under `deploy/slurm` named `.env` with the suffix `.local`. It sources that file as Bash, so use only trusted settings. Values assigned there override exports.

| Setting | Accelerator cluster | CPU cluster |
| --- | --- | --- |
| SSH alias | `HETEROBENCH_DCU_SSH_ALIAS` | `HETEROBENCH_CPU_SSH_ALIAS` |
| Absolute remote work directory | `HETEROBENCH_DCU_REMOTE_DIR` | `HETEROBENCH_CPU_REMOTE_DIR` |
| Slurm account | `HETEROBENCH_DCU_SLURM_ACCOUNT` | `HETEROBENCH_CPU_SLURM_ACCOUNT` |
| Partition | `HETEROBENCH_DCU_PARTITION` | `HETEROBENCH_CPU_PARTITION` |
| Space-separated modules | `HETEROBENCH_DCU_MODULES` | `HETEROBENCH_CPU_MODULES` |
| Activation script | `HETEROBENCH_DCU_VENV_ACTIVATE` | `HETEROBENCH_CPU_VENV_ACTIVATE` |
| Interpreter (defaults to `python3`) | `HETEROBENCH_DCU_PYTHON_BIN` | `HETEROBENCH_CPU_PYTHON_BIN` |
| CPU thread counts in run order | — | `HETEROBENCH_CPU_THREADS` (default `'32 16 8 1'`) |

Use directories visible to the corresponding login and compute nodes. Use absolute paths without spaces, tilde expansion or parent traversal. If both sides share storage, use separate directories to keep pulls independent.

For a single host, unset or empty side-specific values inherit `HETEROBENCH_SSH_ALIAS`, `HETEROBENCH_REMOTE_DIR`, `HETEROBENCH_SLURM_ACCOUNT`, `HETEROBENCH_TORCH_MODULE` and `HETEROBENCH_PYTHON_BIN`, respectively. Clear the template's side-specific `python3` values to inherit a different shared interpreter. Each side needs its own partition setting.

- DCU jobs request one DCU by default. Override `HETEROBENCH_DCU_GRES` with a single `name:count` or `name:type:count` resource with positive count. CPU jobs omit hints unless `HETEROBENCH_CPU_HINT` is set, for example to `nomultithread`.
- Jobs load the selected modules in order and then source an optional activation **file**. Use the path to a venv's `bin/activate` or a trusted shell script that initializes Conda and activates the intended environment. Select a matching interpreter and torch build, such as Python 3.10 with a DTK-compatible PyTorch 2.1 wheel on DCU and Python 3.12 with a compatible CPU build.
- For a DTK container, set `HETEROBENCH_DCU_CONTAINER_IMAGE` to a pre-staged local image on the DCU cluster. The job prefers Apptainer and falls back to Singularity. Both use `exec --rocm --bind "$PWD:$PWD" --pwd "$PWD"`. Module loading and activation run on the host. Select an interpreter available inside the image and leave host venv activation empty when the image supplies torch.
- Both jobs default to `HETEROBENCH_WEIGHTS_SOURCE=synthetic` for deterministic seeded weights and real inference. For `local`, stage compatible model state dictionaries on each cluster in `HETEROBENCH_WEIGHTS_DIR` (default `weights`), visible inside any container. Use `minilm.pt` and `resnet18.pth` matching the implementations in `workloads.py`. The optional prefetch helper's raw MiniLM snapshot needs conversion before use. Compute jobs never download weights.

## Day 0 — five-minute probes

```bash
kit=deploy/slurm/sync_and_submit.sh
bash "$kit"                        # Dry-run both probes
bash "$kit" --dry-run probe_dcu
bash "$kit" --dry-run probe_cpu
bash "$kit" --submit probe         # Submit both, or use probe_dcu or probe_cpu alone
bash "$kit" pull                   # After the jobs finish
```

Only `--submit` pushes code and invokes `sbatch`. The helper passes the account, partition and applicable resource flags explicitly. When submitting directly with `sbatch`, provide those flags yourself. The push includes Python sources and Slurm scripts. It excludes environment files, Git metadata, caches, logs, weights and results. When local `rsync` is missing, the helper automatically streams tar over SSH in both directions. On Windows, Git Bash needs SSH and tar on PATH. The remote shell needs tar and find with null-delimited file list support.

Each job writes `results/raw/<job_id>/probe_dcu.json` or `probe_cpu.json` remotely. The explicit `pull` command transfers only JSON files to `results/raw/dcu/<job_id>/` and `results/raw/cpu/<job_id>/`. Missing aliases or directories in the configuration cause that side to be skipped. On shared storage with a single shared work directory, both pulls see all JSON files.

Check `torch_version`, `hip_version`, `dtk_version`, `rocm_path`, `device_name` and `vram_gib`. Custom installation prefixes are redacted. Require `accelerator_available=true` on DCU and `smoke.fp32=PASS` on both sides. A null `bf16_supported` means the capability query was unavailable or skipped. Check `probe_errors` for exception classes and `smoke.bf16` for the independent kernel result.

## Day 1 — crossover matrix

Set `HETEROBENCH_CPU_THREADS` before submission to a space-separated list of positive integers. An unset or empty value defaults to `'32 16 8 1'`. The CPU job runs each model in a fresh process at each thread count, multi-core first so a slow single-thread sweep cannot delay those results.

To reproduce the [completed CPU matrix](REAL_HARDWARE_RESULTS.md), omit the single-thread sweep with `export HETEROBENCH_CPU_THREADS='32 16 8'`.

```bash
bash "$kit" --dry-run bench
bash "$kit" --submit bench         # Or submit dcu and cpu32 individually
bash "$kit" pull                   # After completion

export PYTHONPATH=src
inputs=(results/raw/cpu/*/cpu_*.json results/raw/dcu/*/dcu_*.json)
python -B -m heterobench.cli analyze --inputs "${inputs[@]}" --out results/summary.json
python -B -m heterobench.cli report --inputs "${inputs[@]}" --out results/dashboard.html
```

Select only matching job IDs if earlier runs remain. Both jobs use batches 1, 4, 16 and 64, MiniLM lengths 32, 128 and 256, and ResNet-18 images at 224 × 224. Each case uses 10 warmups and 100 iterations.

### 48-hour eager FP32 stop rule

Start with `HETEROBENCH_EXTRA_PRECISION` empty. Require a successful eager FP32 baseline before setting it to `fp16` for a second DCU pass. If FP16 is unsupported, keep the FP32 baseline (`STOP_AT_EAGER_FP32`). A BF16 query failure alone does not invalidate FP32. If torch or HIP is missing or FP32 fails, check the runtime, resource request and modules before retrying. Missing SMI tools are optional. If a batch exhausts device memory, record the largest feasible batch and compare only overlapping inputs.

The separate CLI `--backend mock` produces **SYNTHETIC MOCK DEMO** data. Exclude those files from hardware comparisons.
