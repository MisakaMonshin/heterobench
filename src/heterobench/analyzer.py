"""Cross-backend crossover analysis and SLA-based configuration recommendation."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

from .schema import (
    BenchmarkRecord,
    BenchmarkRun,
    CrossoverEntry,
    RecommendationResult,
)


def merge_runs(runs: Sequence[BenchmarkRun]) -> tuple[list[BenchmarkRecord], bool]:
    """Flatten records across multiple BenchmarkRun payloads."""
    if not runs:
        raise ValueError("At least one BenchmarkRun is required")
    merged: list[BenchmarkRecord] = []
    any_mock = False
    for run in runs:
        any_mock = any_mock or bool(run.synthetic_mock_demo)
        merged.extend(run.records)
    return merged, any_mock


def _best_cpu_per_batch(records: Iterable[BenchmarkRecord], metric_mode: str) -> dict[int, BenchmarkRecord]:
    best: dict[int, BenchmarkRecord] = {}
    for rec in records:
        if rec.backend != "cpu":
            continue
        cur = best.get(rec.batch_size)
        if cur is None or rec.timing(metric_mode).p50_ms < cur.timing(metric_mode).p50_ms:
            best[rec.batch_size] = rec
    return best


def _best_accel_per_batch(records: Iterable[BenchmarkRecord], metric_mode: str) -> dict[int, BenchmarkRecord]:
    best: dict[int, BenchmarkRecord] = {}
    for rec in records:
        if rec.backend == "cpu":
            continue
        cur = best.get(rec.batch_size)
        if cur is None or rec.timing(metric_mode).p50_ms < cur.timing(metric_mode).p50_ms:
            best[rec.batch_size] = rec
    return best


def compute_crossovers(runs: Sequence[BenchmarkRun]) -> list[CrossoverEntry]:
    """Compute CPU vs accelerator crossover points per (model, shape, precision, metric_mode)."""
    records, _ = merge_runs(runs)
    groups: dict[tuple[str, int | None, tuple[int, ...] | None, str], list[BenchmarkRecord]] = defaultdict(list)
    for rec in records:
        shape_key = tuple(rec.input_shape) if rec.input_shape is not None else None
        groups[(rec.model, rec.seq_len, shape_key, rec.precision)].append(rec)

    entries: list[CrossoverEntry] = []
    for (model, seq_len, shape_key, precision) in sorted(groups.keys()):
        grp = groups[(model, seq_len, shape_key, precision)]
        input_shape = list(shape_key) if shape_key is not None else None
        for mode in ("end_to_end", "model_only"):
            cpu_map = _best_cpu_per_batch(grp, mode)
            acc_map = _best_accel_per_batch(grp, mode)
            overlap = sorted(set(cpu_map.keys()) & set(acc_map.keys()))
            if not overlap:
                entries.append(
                    CrossoverEntry(
                        model=model,
                        seq_len=seq_len,
                        input_shape=input_shape,
                        precision=precision,
                        metric_mode=mode,
                        classification="insufficient_overlap",
                        overlap_batches=[],
                    )
                )
                continue

            diffs = [
                (bs, acc_map[bs].timing(mode).p50_ms - cpu_map[bs].timing(mode).p50_ms)
                for bs in overlap
            ]
            # diff < 0 means accelerator faster than CPU
            if all(d < 0 for _, d in diffs):
                cls = "accelerator_always_faster"
                discrete = overlap[0]
                interp = None
            elif all(d >= 0 for _, d in diffs):
                cls = "cpu_always_faster"
                discrete = None
                interp = None
            else:
                cls = "crossover_found"
                discrete = next((bs for bs, d in diffs if d < 0), overlap[-1])
                interp = None
                for (b0, d0), (b1, d1) in zip(diffs, diffs[1:]):
                    if d0 >= 0 > d1 and (d0 - d1) != 0:
                        frac = d0 / (d0 - d1)
                        interp = round(b0 + frac * (b1 - b0), 2)
                        break

            entries.append(
                CrossoverEntry(
                    model=model,
                    seq_len=seq_len,
                    input_shape=input_shape,
                    precision=precision,
                    metric_mode=mode,
                    classification=cls,
                    discrete_batch_size=discrete,
                    interpolated_batch_size=interp,
                    overlap_batches=overlap,
                )
            )
    return entries


def recommend_config(
    runs: Sequence[BenchmarkRun],
    *,
    model: str,
    seq_len: int | None = None,
    max_p95_ms: float | None = None,
    min_throughput: float | None = None,
    max_abs_diff: float | None = None,
    metric_mode: str = "end_to_end",
) -> RecommendationResult:
    """Rank configurations meeting SLA + numerical error constraints."""
    if metric_mode not in ("end_to_end", "model_only"):
        raise ValueError(f"Invalid metric_mode: {metric_mode}")
    if max_abs_diff is not None and (
        isinstance(max_abs_diff, bool) or not math.isfinite(max_abs_diff) or max_abs_diff < 0
    ):
        raise ValueError(f"Invalid max_abs_diff: {max_abs_diff}")

    records, any_mock = merge_runs(runs)
    candidates = [
        r for r in records
        if r.model == model and (seq_len is None or r.seq_len == seq_len)
    ]
    if not candidates:
        return RecommendationResult(
            optimal=None,
            rationale=f"No benchmark records match model={model}, seq_len={seq_len}.",
            alternatives=[],
            metric_mode=metric_mode,
            synthetic_mock_demo=any_mock,
        )

    feasible: list[BenchmarkRecord] = []
    unverified_count = 0
    parity_failed_count = 0
    for r in candidates:
        t = r.timing(metric_mode)
        if max_p95_ms is not None and t.p95_ms > max_p95_ms:
            continue
        if min_throughput is not None and t.throughput_samples_s < min_throughput:
            continue
        if max_abs_diff is not None:
            if r.parity is None:
                unverified_count += 1
                continue
            if (
                r.parity.non_finite_count > 0
                or not math.isfinite(r.parity.max_abs_diff)
                or r.parity.max_abs_diff > max_abs_diff
            ):
                parity_failed_count += 1
                continue
        feasible.append(r)

    parity_note = ""
    if unverified_count:
        parity_note += f" Parity gate: excluded {unverified_count} unverified record(s) missing parity."
    if parity_failed_count:
        parity_note += f" {parity_failed_count} record(s) failed parity checks."

    if not feasible:
        closest = sorted(
            candidates,
            key=lambda r: (r.timing(metric_mode).p95_ms, -r.timing(metric_mode).throughput_samples_s),
        )[:3]
        return RecommendationResult(
            optimal=None,
            rationale=(
                f"No configuration satisfied all SLA constraints "
                f"(max_p95_ms={max_p95_ms}, min_throughput={min_throughput}, max_abs_diff={max_abs_diff}). "
                f"Showing lowest-P95 alternatives.{parity_note}"
            ),
            alternatives=closest,
            metric_mode=metric_mode,
            synthetic_mock_demo=any_mock,
        )

    # Prefer highest throughput, then lowest P95 latency, then lowest P50 latency
    ranked = sorted(
        feasible,
        key=lambda r: (
            -r.timing(metric_mode).throughput_samples_s,
            r.timing(metric_mode).p95_ms,
            r.timing(metric_mode).p50_ms,
        ),
    )
    opt = ranked[0]
    ot = opt.timing(metric_mode)
    rationale = (
        f"Selected {opt.backend.upper()} (precision={opt.precision}, batch={opt.batch_size}, "
        f"threads={opt.threads}"
        + (f", seq_len={opt.seq_len}" if opt.seq_len is not None else "")
        + f"): {metric_mode} throughput={ot.throughput_samples_s:.1f} samples/s, "
        f"P95={ot.p95_ms:.2f} ms, P50={ot.p50_ms:.2f} ms"
        + (f", max_abs_diff={opt.parity.max_abs_diff:.2e}" if opt.parity else "")
        + f" ({len(feasible)}/{len(candidates)} candidates met SLA).{parity_note}"
    )
    if any_mock:
        rationale += " [SYNTHETIC MOCK DEMO]"

    return RecommendationResult(
        optimal=opt,
        rationale=rationale,
        alternatives=ranked[1:4],
        metric_mode=metric_mode,
        synthetic_mock_demo=any_mock,
    )


def analyze_runs(runs: Sequence[BenchmarkRun]) -> dict:
    records, any_mock = merge_runs(runs)
    crossovers = compute_crossovers(runs)
    backends = sorted({r.backend for r in records})
    models = sorted({r.model for r in records})
    return {
        "synthetic_mock_demo": any_mock,
        "total_records": len(records),
        "backends": backends,
        "models": models,
        "crossovers": [c.to_dict() for c in crossovers],
    }
