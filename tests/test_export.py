from decimal import Decimal
from pathlib import Path

import pytest

from heterobench import export
from heterobench.gate import FIELDS, encode


@pytest.mark.parametrize("value", [
    "test@" + "example.invalid", "test[at]example.invalid", "test(AT)example[dot]invalid",
    "test＠example.invalid", "138"+"0"*8, "１３８"+"０"*8, "138-"+"0000-0000",
    "C:" + "\\Users\\demo", "c:" + "/users/demo", "/ho"+"me/demo",
    ".".join(["192", "0", "2", "1"]), ".".join(["192", "000", "002", "001"]),
    ".".join(["0xC0", "0x00", "0x02", "0x01"]), str(0xC0000201),
    "svc:8080", "--partition=x", "--queue q", "-p x", "-q y",
    "主机：x", "用户：x", "队列：x", "分区：x", "端口：x",
    *["example."+suffix for suffix in "local internal edu cn com net org".split()],
    *[k+"=x" for k in "host hostname user username port queue queue_name partition".split()],
    # Frozen patterns also reject out-of-range octets and clock-like strings.
    ".".join(["192", "0", "2", "256"]), "09:30:00", "2:1",
])
def test_leak(value):
    with pytest.raises(export.Blocked):
        export.scan(value)


@pytest.mark.parametrize("value", [
    "/home", "Understanding Queue & Partition", "a@@b", "user@", "192.0.2",
    "10"+"3"*9, "2"+"3"*11, "v1", "3x224x224", "p95_ms", "1.2e-8",
])
def test_clean(value):
    export.scan(value)


def test_private_token_and_line(monkeypatch, tmp_path):
    import hashlib
    monkeypatch.setattr(export, "BLOCKED", {hashlib.sha256(b"sample").hexdigest()[:24]})
    (tmp_path / "x.json").write_text('[\n"prefixSAMPLE"\n]')
    with pytest.raises(export.Blocked, match="^R5 L2$"):
        export.audit(tmp_path)


@pytest.mark.parametrize("payload", [
    r'{"nested":[{"\u0075ser":"demo"}]}', r'["test\u0040example.invalid"]',
    r'["138' + r'\u0030'*8 + '"]', r'["test\\u0040example.invalid"]',
    r'["\/home\/demo"]', r'["\u4e3b\u673a\uff1ademo"]',
])
def test_decoded_block(tmp_path, monkeypatch, capsys, payload):
    monkeypatch.chdir(tmp_path)
    site = Path("site")
    site.mkdir()
    (site / "input.json").write_text(payload)
    assert export.run() == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err.strip() in {"R1 L1", "R3 L1", "R4 L1"}
    assert not (site / "data/records.json").exists()


@pytest.mark.parametrize("payload", ['{"x":1,"x":2}', '[1,]', '["\x01"]', "[1e309]", "[NaN]"])
def test_strict_input(tmp_path, payload):
    path = tmp_path / "example.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        export.audit(tmp_path)


def test_bom_crlf(tmp_path):
    path = tmp_path / "example.json"
    path.write_bytes(b'\xef\xbb\xbf[\r\n{}, [], -0.0, 1.2e-8\r\n]')
    assert export.read(path) == [{}, [], 0, Decimal("1.2e-8")]
    assert "-0.0" not in encode(export.read(path))


def test_public_digest():
    export.audit(Path("site"))
    records = export.read(Path("site/data/records.json"))
    digest = export.read(Path("results/real_20261227/digest.json"))
    assert len(records) == len(digest) == 80
    assert len({tuple(row[k] for k in FIELDS) for row in records}) == 80
    assert sum(row["device"] == "CPU" for row in records) == 48
    for i, (r, d) in enumerate(zip(records, digest), 1):
        assert r == dict(record_id=f"R{i:03}", baseline_version="v1",
                         model={"minilm": "MiniLM", "resnet18": "ResNet-18"}[d["model"]],
                         seq_len_or_input_shape=d["seq_len"] or "3x224x224",
                         batch_size=d["batch"], device=d["backend"].upper(),
                         precision=d["precision"].upper(),
                         threads=d["threads"] if d["backend"] == "cpu" else None,
                         runtime_env_key="env-01" if d["backend"] == "cpu" else "env-02",
                         p50_ms=d["e2e_p50"], p95_ms=d["e2e_p95"], cos=d["cos"],
                         max_abs_diff=d["max_diff"], vram_mib=d["vram_mib"])


def test_offline_site_matches_export():
    site = Path("site")
    page = (site / "index.html").read_text(encoding="utf-8")
    records = (site / "data/records.json").read_text(encoding="utf-8")
    assert page == export.embed_records(page, records)
    assert 'href="./tokens.css"' in page
    css = (site / "tokens.css").read_bytes()
    assert css == Path("src/heterobench/tokens.css").read_bytes()
    assert css.startswith(b":root {") and b"\r" not in css


def test_inline_data_cannot_close_script():
    template = '<script id="bench-data" type="application/json"></script>'
    payload = '["</ScRiPt><script>alert(1)</script>"]'
    page = export.embed_records(template, payload)
    assert page.lower().count("</script>") == 1
    assert export.decode(page.split(">", 1)[1].split("<", 1)[0]) == export.decode(payload)


@pytest.mark.skipif(not Path("results/raw").exists(), reason="private measurement files absent")
def test_raw_projection():
    assert export.project(Path("results")) == export.read(Path("site/data/records.json"))
