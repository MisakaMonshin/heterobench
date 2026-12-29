"""Tests for zero-CDN HTML dashboard and end-to-end CLI commands."""

import json
import re
from pathlib import Path

from heterobench.cli import main


def test_cli_roundtrip_and_zero_cdn_dashboard(tmp_path):
    probe_p = tmp_path / "probe.json"
    cpu_p = tmp_path / "cpu.json"
    dcu_p = tmp_path / "dcu.json"
    sum_p = tmp_path / "summary.json"
    html_p = tmp_path / "dashboard.html"
    rec_p = tmp_path / "rec.json"

    assert main(["probe", "--no-smoke", "--out", str(probe_p)]) == 0
    assert main([
        "run", "--backend", "mock", "--mock-role", "cpu", "--model", "minilm",
        "--batches", "1,4,16", "--seq-lens", "32,128", "--threads", "1,8",
        "--warmup", "1", "--iters", "5", "--out", str(cpu_p),
    ]) == 0
    assert main([
        "run", "--backend", "mock", "--mock-role", "dcu", "--model", "minilm",
        "--batches", "1,4,16", "--seq-lens", "32,128", "--threads", "1",
        "--warmup", "1", "--iters", "5", "--out", str(dcu_p),
    ]) == 0
    assert main(["analyze", "--inputs", str(cpu_p), str(dcu_p), "--out", str(sum_p)]) == 0
    assert main(["report", "--inputs", str(cpu_p), str(dcu_p), "--out", str(html_p)]) == 0
    assert main([
        "recommend", "--inputs", str(cpu_p), str(dcu_p), "--model", "minilm",
        "--seq-len", "128", "--max-p95-ms", "200", "--out", str(rec_p),
    ]) == 0

    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    assert summary["synthetic_mock_demo"] is True
    assert len(summary["crossovers"]) >= 2

    html = html_p.read_text(encoding="utf-8")
    assert "SYNTHETIC MOCK DEMO" in html
    assert not re.search(r'(?:src|href)=["\']https?://', html, re.I)
    assert "records" in html and "crossovers" in html
    assert Path("site/tokens.css").read_text(encoding="utf-8") in html
    assert not re.search(r"<(?:script|link)\b[^>]*\b(?:src|href)=", html, re.I)
    assert '<script id="bench-data" type="application/json">' in html
    assert 'id="main-content"' in html
