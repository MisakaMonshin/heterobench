"""Tests for schema validation, finite JSON enforcement, and privacy redaction."""

from unittest import TestCase

from heterobench.schema import (
    BenchmarkRecord,
    BenchmarkRun,
    ParityRecord,
    ProbeReport,
    TimingStats,
    sanitize,
)


def _stats(p50: float = 10.0, p95: float = 12.0) -> TimingStats:
    return TimingStats(p50_ms=p50, p95_ms=p95, mean_ms=p50, std_ms=0.5, throughput_samples_s=100.0)


def test_sanitize_redacts_private_fields_and_paths():
    raw = {
        "username": "<user>",
        "hostname": "<host>",
        "account": "<account>",
        "queue": "<queue>",
        "note": r"loaded from C:\Users\<profile>\weights\model.pt and placeholder@example.invalid",
    }
    cleaned = sanitize(raw)
    assert cleaned["username"] == "[redacted]"
    assert cleaned["hostname"] == "[redacted]"
    assert cleaned["account"] == "[redacted]"
    assert cleaned["queue"] == "[redacted]"
    assert "<profile>" not in cleaned["note"]
    assert "placeholder@example.invalid" not in cleaned["note"]


def test_benchmark_record_roundtrip(tmp_path):
    rec = BenchmarkRecord(
        model="minilm",
        backend="dcu",
        batch_size=16,
        threads=1,
        precision="fp32",
        model_only=_stats(4.0, 4.5),
        end_to_end=_stats(6.5, 7.2),
        seq_len=128,
        parity=ParityRecord(1e-5, 5e-6, 6e-6, 0.999999, True, True, 0),
    )
    run = BenchmarkRun(records=[rec], probe=ProbeReport(os="Linux"), synthetic_mock_demo=True)
    out = tmp_path / "run.json"
    run.save(out)
    loaded = BenchmarkRun.load(out)
    assert loaded.synthetic_mock_demo is True
    assert loaded.records[0].h2d_d2h_overhead_ms == 2.5


class SchemaValidationTests(TestCase):
    def test_rejects_invalid_model_and_non_finite(self):
        with self.assertRaises(ValueError):
            BenchmarkRecord(
                model="resnet18",
                backend="cpu",
                batch_size=1,
                threads=1,
                precision="fp32",
                model_only=_stats(),
                end_to_end=_stats(),
                seq_len=128,
            )
        with self.assertRaises(ValueError):
            TimingStats(p50_ms=float("nan"), p95_ms=1.0, mean_ms=1.0, std_ms=0.0, throughput_samples_s=1.0)
