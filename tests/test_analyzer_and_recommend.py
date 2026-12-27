"""Tests for crossover classification and SLA recommendation engine."""

from heterobench.analyzer import compute_crossovers, recommend_config
from heterobench.schema import BenchmarkRecord, BenchmarkRun, ParityRecord, TimingStats


def _rec(backend, batch, p50, p95=None, thr=None, threads=1, model="minilm", seq_len=128, max_diff=1e-5):
    p95 = p95 if p95 is not None else p50 * 1.1
    thr = thr if thr is not None else batch / (p50 / 1000.0)
    ts = TimingStats(p50_ms=p50, p95_ms=p95, mean_ms=p50, std_ms=0.1, throughput_samples_s=thr)
    return BenchmarkRecord(
        model=model,
        backend=backend,
        batch_size=batch,
        threads=threads,
        precision="fp32",
        model_only=ts,
        end_to_end=ts,
        seq_len=seq_len,
        parity=ParityRecord(max_diff, max_diff / 2, max_diff / 2, 0.99999, max_diff <= 1e-4, max_diff <= 1e-3, 0),
    )


def test_crossover_found_interpolated():
    cpu = BenchmarkRun(records=[_rec("cpu", 1, 2.0, threads=8), _rec("cpu", 16, 20.0, threads=8)])
    dcu = BenchmarkRun(records=[_rec("dcu", 1, 5.0), _rec("dcu", 16, 10.0)])
    entries = compute_crossovers([cpu, dcu])
    e2e = [e for e in entries if e.metric_mode == "end_to_end"][0]
    assert e2e.classification == "crossover_found"
    assert e2e.discrete_batch_size == 16
    assert e2e.interpolated_batch_size is not None and 1 < e2e.interpolated_batch_size < 16


def test_crossover_always_and_insufficient_overlap():
    cpu = BenchmarkRun(records=[_rec("cpu", 1, 10.0)])
    dcu = BenchmarkRun(records=[_rec("dcu", 1, 3.0)])
    assert compute_crossovers([cpu, dcu])[0].classification == "accelerator_always_faster"

    dcu_disjoint = BenchmarkRun(records=[_rec("dcu", 64, 3.0)])
    assert compute_crossovers([cpu, dcu_disjoint])[0].classification == "insufficient_overlap"


def test_sla_recommendation_and_infeasible():
    run = BenchmarkRun(records=[
        _rec("cpu", 1, 2.0, p95=2.5, thr=400.0, threads=8),
        _rec("dcu", 16, 8.0, p95=9.5, thr=2000.0, max_diff=5e-4),
    ])
    res = recommend_config([run], model="minilm", max_p95_ms=10.0, max_abs_diff=1e-3)
    assert res.optimal is not None and res.optimal.backend == "dcu"

    strict = recommend_config([run], model="minilm", max_p95_ms=1.0)
    assert strict.optimal is None
    assert len(strict.alternatives) == 2
