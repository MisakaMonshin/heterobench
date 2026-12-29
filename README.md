# HeteroBench

[在线交互演示](https://misakamonshin.github.io/heterobench/)

![heterobench 首屏预览](docs/preview.png)

**Reproducible heterogeneous AI inference benchmarking, crossover analysis, and SLA-based configuration selection.**

HeteroBench answers a practical deployment question for compact neural models (`all-MiniLM-L6-v2` and `ResNet-18`):

> *Across batch size, sequence length / input shape, CPU thread scaling, and precision, where is the real crossover point between a multi-core CPU and a 16 GB accelerator — once H2D/D2H transfer overhead and numerical parity are accounted for?*

## Real Hardware Highlights

The 80 measurements cover real inference with seeded synthetic weights. In FP32, the 16 GB Hygon DCU (Device 66a1) beat the Hygon C86 7285 CPU's best median latency at every tested batch size. **No crossover appeared**, even at batch 1 with transfers included.

- Moving from 16 to 32 CPU threads increased end-to-end p95 latency in 12 of 16 cases.
- DCU FP16 was slower than FP32 at batches 1 and 4. At batch 64, three of four workloads ran faster and used 16.8%–45.0% less peak VRAM. MiniLM at 32 tokens was the exception.

[See all 80 measurements, numerical parity checks and limitations](docs/REAL_HARDWARE_RESULTS.md).

## Key Design Principles

- **Zero mandatory runtime dependencies**: The core package (`schema`, `probe`, `analyzer`, `dashboard`, `cli`, and deterministic `mock` backend) runs on **Python 3.10+ stdlib only**. `torch` is an optional extra (`pip install -e ".[torch]"`).
- **Honest timing separation**: Measures **`model_only`** (pre-staged device tensor) and **`end_to_end`** (host → H2D → forward → D2H + sync) separately, with explicit accelerator synchronization.
- **Cross-backend numerical parity**: Checks every target run against CPU FP32 (`max_abs_diff`, `mean_abs_diff`, `rmse`, `min_cosine_sim`, `allclose_1e4`, `allclose_1e3`, `non_finite_count`).
- **Privacy by default**: JSON outputs automatically redact usernames, home directories, hostnames, and login/account/queue fields unless explicitly opted in.
- **Offline HPC friendly**: Pure-`torch.nn` `all-MiniLM-L6-v2` and `ResNet-18` support deterministic `--weights-source synthetic` for compute nodes without internet, plus `--weights-source local` for cached checkpoints.
- **Zero-CDN interactive report**: Single-file offline `dashboard.html` with inline SVG charts, crossover markers, transfer-overhead breakdown, parity table, and an in-browser SLA recommender.

## Architecture

```text
src/heterobench/
├── schema.py      # Strict dataclasses, finite JSON I/O, privacy redaction
├── probe.py       # OS/CPU/RAM/PyTorch/CUDA/HIP/DTK probe + eager FP32 stop rule
├── workloads.py   # Pure torch.nn MiniLM & ResNet-18 + stdlib mock backend
├── runner.py      # Warmup + synced model_only / end_to_end loops + parity check
├── analyzer.py    # CPU vs accelerator crossover detection + SLA recommender
├── dashboard.py   # Single-file zero-CDN offline interactive HTML dashboard
└── cli.py         # `heterobench` CLI (probe / run / analyze / recommend / report)
deploy/slurm/      # Parameterized zero-PII Slurm templates & sync helper
docs/              # Day-0 / Day-1 cluster quickstart & 48h stop-rule guide
```

## Quickstart (Zero-Dependency Demo)

> **SYNTHETIC MOCK DEMO** — Files under `examples/` carry `"synthetic_mock_demo": true` and display a dashboard warning. They exercise the code and UI only. They contain no hardware measurements.

```bash
export PYTHONPATH=src

# 1. Inspect local environment
python -B -m heterobench.cli probe --out /tmp/probe.json

# 2. Generate clearly labeled synthetic mock demo runs (NOT real hardware data)
python -B -m heterobench.cli run --backend mock --mock-role cpu --model minilm \
  --batches 1,4,16,64 --seq-lens 32,128,256 --threads 1,8,16,32 --out examples/mock_cpu_demo.json
python -B -m heterobench.cli run --backend mock --mock-role dcu --model minilm \
  --batches 1,4,16,64 --seq-lens 32,128,256 --threads 1 --out examples/mock_dcu_demo.json

# 3. Analyze crossovers & build offline dashboard
python -B -m heterobench.cli analyze --inputs examples/mock_cpu_demo.json examples/mock_dcu_demo.json \
  --out examples/demo_summary.json
python -B -m heterobench.cli report --inputs examples/mock_cpu_demo.json examples/mock_dcu_demo.json \
  --out examples/demo_dashboard.html

# 4. Query SLA-based configuration recommendation
python -B -m heterobench.cli recommend --inputs examples/mock_cpu_demo.json examples/mock_dcu_demo.json \
  --model minilm --seq-len 128 --max-p95-ms 25 --metric-mode end_to_end
```

## Real Hardware & HPC Slurm Workflow

1. Install PyTorch matching your CUDA or HIP/DTK backend.
2. Use `deploy/slurm/.env.example` as a reference and export independent CPU and DCU settings from a trusted shell outside the repository.
3. Follow [docs/CLUSTER_QUICKSTART.md](docs/CLUSTER_QUICKSTART.md) for the Day-0 5-minute probe and Day-1 crossover matrix (enforcing the **48-hour Eager-FP32 Stop Rule**).

## Testing

```bash
uv run --with pytest python -B -m pytest -v tests
```

## Authors

- **MisakaMonshin**
- **Startorch Academy (星炬学院)** — Multi-agent research & engineering collaboration

## License

MIT
