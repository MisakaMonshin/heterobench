"""Tests for crossover classification and SLA recommendation engine."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("limit", [-1, float("nan"), float("inf"), True, False])
def test_invalid_error_budget(limit):
    with pytest.raises(ValueError, match="Invalid max_abs_diff:"):
        recommend_config([], model="minilm", max_abs_diff=limit)


def test_missing_parity_requires_explicit_performance_only_mode():
    fast = _rec("cpu", 1, 1.0)
    fast.parity = None
    verified = _rec("dcu", 1, 2.0)
    run = BenchmarkRun(records=[fast, verified])

    result = recommend_config([run], model="minilm", max_abs_diff=1e-3)
    assert result.optimal is verified
    assert result.alternatives == []
    assert "excluded 1 unverified record(s) missing parity" in result.rationale

    perf = recommend_config([run], model="minilm", max_abs_diff=None)
    assert perf.optimal is fast
    assert "unverified" not in perf.rationale


def test_all_candidates_missing_parity():
    run = BenchmarkRun(records=[_rec("cpu", 1, 1.0), _rec("dcu", 1, 2.0)])
    for record in run.records:
        record.parity = None
    result = recommend_config([run], model="minilm", max_abs_diff=1e-3)
    assert result.optimal is None
    assert "excluded 2 unverified record(s) missing parity" in result.rationale
    assert "failed parity" not in result.rationale


@pytest.mark.parametrize("diff, non_finite", [
    (0.0, 1), (float("inf"), 0), (float("nan"), 0), (1e-3 + 1e-7, 0),
])
def test_failed_parity_is_distinct_from_missing(diff, non_finite):
    record = _rec("cpu", 1, 1.0, max_diff=diff)
    record.parity.non_finite_count = non_finite
    result = recommend_config([BenchmarkRun(records=[record])], model="minilm", max_abs_diff=1e-3)
    assert result.optimal is None
    assert "1 record(s) failed parity checks" in result.rationale
    assert "unverified" not in result.rationale


@pytest.mark.parametrize("limit", [0.0, 1e-3])
def test_error_budget_is_inclusive(limit):
    record = _rec("cpu", 1, 1.0, max_diff=limit)
    result = recommend_config([BenchmarkRun(records=[record])], model="minilm", max_abs_diff=limit)
    assert result.optimal is record


def test_cpu_thread_sql_audit():
    root = Path(__file__).resolve().parents[1]
    rows = json.loads((root / "site/data/records.json").read_text(encoding="utf-8"))
    guide = (root / "docs/PRODUCT_DECISION_GUIDE.md").read_text(encoding="utf-8")
    uniqueness = """
SELECT COUNT(*) AS duplicate_groups
FROM (
    SELECT 1 FROM records
    GROUP BY model, seq_len_or_input_shape, batch_size, device,
             precision, threads, runtime_env_key
    HAVING COUNT(*) > 1
) AS duplicates;
"""
    pairing = """
SELECT COUNT(*) AS paired_cnt,
       SUM(CASE WHEN b.p50_ms < a.p50_ms THEN 1 ELSE 0 END) AS p50_down_cnt,
       SUM(CASE WHEN b.p95_ms > a.p95_ms THEN 1 ELSE 0 END) AS p95_up_cnt
FROM records AS a
JOIN records AS b
  ON a.model = b.model
 AND a.seq_len_or_input_shape = b.seq_len_or_input_shape
 AND a.batch_size = b.batch_size
 AND a.precision = b.precision
 AND a.runtime_env_key = b.runtime_env_key
WHERE a.device = 'CPU' AND a.threads = 16
  AND b.device = 'CPU' AND b.threads = 32;
"""
    assert uniqueness in guide and pairing in guide
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE TABLE records (
            model, seq_len_or_input_shape, batch_size, device, precision,
            threads, runtime_env_key, p50_ms, p95_ms
        )""")
        db.executemany("""INSERT INTO records VALUES (
            :model, :seq_len_or_input_shape, :batch_size, :device, :precision,
            :threads, :runtime_env_key, :p50_ms, :p95_ms
        )""", rows)
        assert db.execute(uniqueness).fetchall() == [(0,)]
        assert db.execute(pairing).fetchall() == [(16, 13, 12)]
