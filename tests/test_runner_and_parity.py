"""Tests for runner timing statistics, parity metrics, and mock backend."""

import math

from heterobench.runner import check_parity, compute_timing_stats, run_benchmark


def test_timing_stats_basic():
    stats = compute_timing_stats([10.0, 20.0, 30.0, 40.0, 50.0], batch_size=4)
    assert math.isclose(stats.p50_ms, 30.0)
    assert stats.p95_ms >= stats.p50_ms
    assert stats.throughput_samples_s > 0.0


def test_parity_exact_and_non_finite():
    exact = check_parity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert exact.max_abs_diff == 0.0
    assert math.isclose(exact.min_cosine_sim, 1.0)
    assert exact.allclose_1e4 is True
    assert exact.non_finite_count == 0

    bad = check_parity([1.0, 2.0], [math.nan, 2.0])
    assert bad.non_finite_count == 1
    assert bad.allclose_1e3 is False


def test_mock_backend_marks_synthetic_and_separates_overhead():
    run = run_benchmark(
        backend="mock",
        mock_role="dcu",
        model="minilm",
        batches=(1, 4, 16),
        seq_lens=(32, 128),
        threads=(1,),
        precisions=("fp32",),
        warmup=2,
        iters=10,
    )
    assert run.synthetic_mock_demo is True
    assert len(run.records) == 6
    assert all(r.end_to_end_ms >= r.model_only_ms for r in run.records)
    assert all(r.parity is not None and r.parity.non_finite_count == 0 for r in run.records)
