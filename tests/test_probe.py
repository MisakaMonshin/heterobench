"""Tests for environment probe graceful fallback without PyTorch."""

import sys

from heterobench.probe import run_probe


def test_probe_runs_cleanly_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    rep = run_probe(run_smoke=True)
    assert rep.python_version != ""
    assert rep.accelerator_available is False
    assert rep.stop_rule == "NO_TORCH_CPU_ONLY"
    assert rep.smoke["fp32"] == "SKIPPED"


def test_probe_no_smoke():
    rep = run_probe(run_smoke=False)
    assert rep.smoke == {"fp32": "SKIPPED", "fp16": "SKIPPED", "bf16": "SKIPPED"}
