import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

from heterobench import gate
from heterobench.cli import main


@pytest.fixture
def docs():
    base = json.loads(Path("tests/fixtures/baseline.json").read_text())
    policy = json.loads(Path("policies/regression.json").read_text())
    return base, deepcopy(base), policy


@pytest.fixture
def invoke(tmp_path, capsys):
    def check(inputs, code=0, error=None, out=None):
        args = ["gate", "--json"]
        for name, data in zip(("baseline", "candidate", "policy"), inputs):
            path = tmp_path / name
            if data is not None:
                text = data if isinstance(data, str) else gate.encode(data)
                path.write_text(text, encoding="utf-8-sig")
            args.extend(["--" + name, str(path)])
        if out:
            args.extend(["--out", str(out)])
        assert main(args) == code
        raw = capsys.readouterr().out
        report = json.loads(raw, parse_float=Decimal)
        assert report["exit_code"] == code
        assert report["status"] == ["PASS", "FAIL", "INVALID"][code]
        if error:
            assert report["errors"][0]["code"] == error
            assert report["checks"] == []
        else:
            assert report["errors"] == []
            assert report["checks"]
        if out and code != 2:
            assert out.read_text() == raw
        return report
    return check


@pytest.mark.parametrize("token,error", [
    ("true", "SCHEMA"), ('"1"', "SCHEMA"), ("08", "SCHEMA"), ("0x80", "SCHEMA"),
    ("-1", "SCHEMA"), ("1e999", "NON_FINITE"), ("-1e999", "NON_FINITE"),
    ("1e309", "NON_FINITE"), ("NaN", "NON_FINITE"), ("Infinity", "NON_FINITE"),
    ("-Infinity", "NON_FINITE"), ("1,", "SCHEMA"), ('1, "p95_ms": 2', "DUPLICATE"),
    ("null", "MISSING_METRIC"),
])
def test_numbers(docs, invoke, token, error):
    b, c, p = docs
    invoke((b, gate.encode(c).replace(": 10", ": " + token), p), 2, error)


@pytest.mark.parametrize("field,value", [
    ("batch_size", True), ("batch_size", 1.0), ("threads", False), ("threads", 0),
    ("threads", -1), ("threads", 1.5), ("threads", None), ("device", "DCU"),
    ("device", "gpu"), ("precision", "fp32"), ("runtime_env_key", " "),
    ("model", []), ("record_id", ""), ("note", 1), ("seq_len_or_input_shape", "3X224"),
    ("seq_len_or_input_shape", "3x0"), ("seq_len_or_input_shape", True),
    ("metrics", {"cos": 1.1}), ("metrics", {"cos": -1.1}), ("metrics", {"p99": 0}),
])
def test_closed_row(docs, invoke, field, value):
    docs[1]["records"][0][field] = value
    invoke(docs, 2, "SCHEMA")


@pytest.mark.parametrize("change", [
    {"limits": {}}, {"limits": {"cos": 2}}, {"limits": {"p95_ms": -1}},
    {"limits": {"p95_ms": True}}, {"limits": {"p99_ms": 1}}, {"op": "rel_gt"},
    {"key": []},
])
def test_rule(docs, invoke, change):
    docs[2]["rules"][0].update(change)
    invoke(docs, 2, "SCHEMA")


@pytest.mark.parametrize("value,code", [("2.1", 0), ("2.1000000000000001", 1),
                                       ("2.1" + "0"*40 + "1", 1), ("-0.0", 0)])
def test_exact(docs, invoke, value, code, tmp_path):
    b, c, p = docs
    b["records"][0]["metrics"]["p95_ms"] = 2
    c["records"][0]["metrics"]["p95_ms"] = Decimal(value)
    p["rules"][0]["limits"]["p95_ms"] = Decimal("0.05")
    report = invoke(docs, code, out=tmp_path / "reports/report.json")
    check = report["checks"][0]
    assert check["observed"] == (-1 if value == "-0.0" else Decimal(".05"))
    assert check["candidate"] == Decimal(value)
    assert check["reason"] == ("THRESHOLD" if code else "OK")


@pytest.mark.parametrize("metric,bad", [("p50_ms", "1.11"), ("p95_ms", "1.11"),
                                       ("max_abs_diff", "1.0000000000000001"),
                                       ("cos", "0.9989999999999999")])
def test_each_threshold(docs, invoke, metric, bad):
    b, c, p = docs
    limits = dict(p95_ms=.1, p50_ms=.1, max_abs_diff=1, cos=.999)
    p["rules"][0]["limits"] = limits
    b["records"][0]["metrics"] = dict.fromkeys(limits, 1)
    values = dict(limits, p50_ms=1.1, p95_ms=1.1)
    c["records"][0]["metrics"] = values
    invoke(docs)
    values[metric] = Decimal(bad)
    checks = invoke(docs, 1)["checks"]
    assert [x["metric"] for x in checks] == sorted(limits)
    assert [x["metric"] for x in checks if x["status"] == "FAIL"] == [metric]


@pytest.mark.parametrize("zero", [0, -0.0])
def test_zero_base(docs, invoke, zero):
    docs[0]["records"][0]["metrics"]["p95_ms"] = zero
    invoke(docs, 2, "SCHEMA")


def test_escaped_duplicate(docs, invoke):
    b, c, p = docs
    invoke((b, gate.encode(c).replace("{", r'{"versio\u006e":"x",', 1), p), 2, "DUPLICATE")


def test_rounding_and_tiny_inputs(docs, invoke):
    b, c, p = docs
    b["records"][0]["metrics"]["p95_ms"] = 3
    assert invoke(docs, 1)["checks"][0]["observed"] == Decimal("2.33333333333")
    c["records"][0]["metrics"]["p95_ms"] = Decimal("1e-99999999")
    assert invoke(docs)["checks"][0]["observed"] == -1


def test_key_overflow_and_missing_rules(docs, invoke):
    b, c, p = docs
    invoke((b, gate.encode(c).replace("128", "1e309"), p), 2, "NON_FINITE")
    p["rules"].clear()
    invoke(docs, 2, "MISSING_POLICY")


def test_order_and_big_keys(docs, invoke):
    b, c, p = docs
    for i, size in enumerate([2**53, 2**53+1, "3x224x224"]):
        row = dict(b["records"][0], record_id=str(i), seq_len_or_input_shape=size,
                   device="DCU", threads=None)
        b["records"].append(row)
        c["records"].insert(0, row)
        p["rules"].append(dict(key=[row[k] for k in gate.FIELDS], limits={"p95_ms": 0}))
    assert [x["baseline_id"] for x in invoke(docs)["checks"]] == ["r1", "0", "1", "2"]
    p["rules"].pop()
    invoke(docs, 2, "MISSING_POLICY")
    b["records"].pop()
    invoke(docs, 2, "MISSING_ROW")
    b["records"][0]["threads"] = 32
    invoke(docs, 2, "INCOMPATIBLE")


@pytest.mark.parametrize("case,error", [
    ("id", "DUPLICATE"), ("key", "DUPLICATE"), ("rule", "DUPLICATE"),
    ("metric", "MISSING_METRIC"), ("empty", "SCHEMA"), ("missing", "SCHEMA"),
    ("unknown", "SCHEMA"), ("schema", "SCHEMA"),
])
def test_invalid_before_failure(docs, invoke, case, error):
    b, c, p = docs
    row = c["records"][0]
    row["metrics"]["p95_ms"] = 100
    if case == "id":
        c["records"].append(dict(row, threads=4))
    elif case == "key":
        c["records"].append(dict(row, record_id="other"))
    elif case == "rule":
        p["rules"] *= 2
    elif case == "metric":
        p["rules"][0]["limits"]["cos"] = 0
    elif case == "empty":
        b["records"].clear()
    elif case == "missing":
        del row["threads"]
    elif case == "unknown":
        b["extra"] = []
    else:
        p["schema_version"] = True
    invoke(docs, 2, error)


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_unreadable(docs, invoke, idx):
    inputs = list(docs)
    inputs[idx] = None
    invoke(inputs, 2, "MISSING_POLICY" if idx == 2 else "IO")


def test_atomic_failure(docs, invoke, tmp_path, monkeypatch):
    out = tmp_path / "saved"
    out.write_text("original")

    def fail(*args):
        raise OSError()

    monkeypatch.setattr(gate.os, "replace", fail)
    invoke(docs, 2, "IO", out)
    assert out.read_text() == "original"
    assert len(list(tmp_path.iterdir())) == 4
