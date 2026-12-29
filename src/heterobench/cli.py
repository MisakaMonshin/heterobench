"""HeteroBench command-line entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .analyzer import analyze_runs, recommend_config
from .dashboard import write_dashboard
from .probe import run_probe
from .runner import run_benchmark
from .schema import BenchmarkRun, save_json


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError(f"Expected positive comma-separated ints, got: {raw}")
    return vals


def _parse_str_csv(raw: str) -> list[str]:
    vals = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise argparse.ArgumentTypeError(f"Expected non-empty comma-separated values, got: {raw}")
    return vals


def _load_runs(paths: Sequence[str]) -> list[BenchmarkRun]:
    return [BenchmarkRun.load(p) for p in paths]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="heterobench",
        description="Heterogeneous AI inference benchmark & SLA configuration decision engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Inspect CPU/OS/PyTorch/HIP/DTK/CUDA environment.")
    p_probe.add_argument("--out", required=True, help="Output JSON path.")
    p_probe.add_argument("--no-smoke", action="store_true", help="Skip matmul smoke checks.")

    p_run = sub.add_parser("run", help="Run inference benchmark matrix.")
    p_run.add_argument("--backend", required=True, choices=("cpu", "dcu", "cuda", "mock"))
    p_run.add_argument("--model", required=True, choices=("minilm", "resnet18"))
    p_run.add_argument("--batches", type=_parse_int_csv, default=[1, 4, 16, 64])
    p_run.add_argument("--seq-lens", type=_parse_int_csv, default=[32, 128, 256])
    p_run.add_argument("--threads", type=_parse_int_csv, default=[1, 8])
    p_run.add_argument("--precisions", type=_parse_str_csv, default=["fp32"])
    p_run.add_argument("--warmup", type=int, default=10)
    p_run.add_argument("--iters", type=int, default=100)
    p_run.add_argument("--weights-source", choices=("synthetic", "local"), default="synthetic")
    p_run.add_argument("--weights-path", default=None)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--mock-role", choices=("cpu", "dcu", "cuda"), default=None)
    p_run.add_argument("--out", required=True, help="Output JSON path.")

    p_ana = sub.add_parser("analyze", help="Merge runs and compute CPU-vs-accelerator crossovers.")
    p_ana.add_argument("--inputs", nargs="+", required=True)
    p_ana.add_argument("--out", required=True)

    p_rec = sub.add_parser("recommend", help="Recommend optimal backend/batch/thread config for SLA.")
    p_rec.add_argument("--inputs", nargs="+", required=True)
    p_rec.add_argument("--model", required=True, choices=("minilm", "resnet18"))
    p_rec.add_argument("--seq-len", type=int, default=None)
    p_rec.add_argument("--max-p95-ms", type=float, default=None)
    p_rec.add_argument("--min-throughput", type=float, default=None)
    p_rec.add_argument("--max-abs-diff", type=float, default=None)
    p_rec.add_argument("--metric-mode", choices=("end_to_end", "model_only"), default="end_to_end")
    p_rec.add_argument("--out", default=None, help="Optional JSON output path.")

    p_rep = sub.add_parser("report", help="Generate zero-CDN interactive HTML dashboard.")
    p_rep.add_argument("--inputs", nargs="+", required=True)
    p_rep.add_argument("--out", required=True)

    gate = sub.add_parser("gate", help="Check a candidate against frozen budgets.")
    for name in ("baseline", "candidate", "policy"):
        gate.add_argument("--" + name, required=True)
    gate.add_argument("--out")
    gate.add_argument("--json", action="store_true")
    sub.add_parser("export", help="Validate and refresh the public records, inline data and site styles.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "gate":
        from . import gate
        return gate.run(args)

    if args.command == "export":
        from . import export
        return export.run()

    if args.command == "probe":
        report = run_probe(run_smoke=not args.no_smoke)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        report.save(out)
        print(f"Probe saved: {out} (stop_rule={report.stop_rule})")
        return 0

    if args.command == "run":
        run = run_benchmark(
            backend=args.backend,
            model=args.model,
            batches=args.batches,
            seq_lens=args.seq_lens,
            threads=args.threads,
            precisions=args.precisions,
            warmup=args.warmup,
            iters=args.iters,
            weights_source=args.weights_source,
            weights_path=args.weights_path,
            seed=args.seed,
            mock_role=args.mock_role,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        run.save(out)
        print(f"Run saved: {out} (records={len(run.records)}, mock={run.synthetic_mock_demo})")
        return 0

    if args.command == "analyze":
        summary = analyze_runs(_load_runs(args.inputs))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_json(out, summary)
        print(f"Summary saved: {out} (crossovers={len(summary['crossovers'])})")
        return 0

    if args.command == "recommend":
        res = recommend_config(
            _load_runs(args.inputs),
            model=args.model,
            seq_len=args.seq_len,
            max_p95_ms=args.max_p95_ms,
            min_throughput=args.min_throughput,
            max_abs_diff=args.max_abs_diff,
            metric_mode=args.metric_mode,
        )
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            res.save(out)
        return 0 if res.optimal is not None else 2

    if args.command == "report":
        dest = write_dashboard(_load_runs(args.inputs), args.out)
        print(f"Dashboard saved: {dest}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
