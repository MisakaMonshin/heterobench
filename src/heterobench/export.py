"""Project the fixed hardware cohort. Never serialize probe or job metadata."""
import hashlib
import html
import re
import sys
import unicodedata
from decimal import Decimal
from pathlib import Path

from .gate import atomic_write, decode, encode

RULES = [
    re.compile(r"(?i)[\w.+-]+@[\w.-]+\.\w+|(?<!\d)1[3-9]\d{9}(?!\d)|[A-Za-z]:[\\/]Users[\\/]|/home/"),
    re.compile(r"(?i)\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:[\w-]+\.)+(?:local|internal|edu|cn|com|net|org)\b|[a-z0-9_\]\-]:\d{1,5}\b"),
    re.compile(r"""(?i)\b(?:host(?:name)?|user(?:name)?|port|queue(?:_name)?|partition)\b["']?\s*[:=]|--(?:partition|queue)[ =]|(?:主机名|端口|队列名)\s*[:：=]"""),
    re.compile(r"(?i)(?:主机|用户|队列|分区)\s*[:=]|(?<!\S)-[pq]\s+|(?<!\d)1[3-9]\d[- ]\d{4}[- ]\d{4}(?!\d)|\b(?:0x[\da-f]{1,2}\.){3}0x[\da-f]{1,2}\b|\b\d{10}\b"),
]
# Truncated SHA-256 fingerprints of case-folded private tokens.
BLOCKED = {
    "ec4843e25a7b6742acbdf361", "ffbe6ef0f775856d95df2aa2",
    "f3450c487f210d4343e73b72", "3b4d13fdf30de05994744539",
    "73e217751cc032c43abf8c08", "3ac19fe4022fe3444358b57b",
    "5647552473927a1ddbd47db1", "8a06814c049bfbd8444d1770",
    "3c8499757eaab971eb513e33",
}


class Blocked(ValueError):
    def __init__(self, rule, line):
        super().__init__(f"R{rule} L{line}")


def scan(text, line=1):
    normalized = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    normalized = re.sub(r"\[at\]|\(at\)", "@", normalized)
    normalized = re.sub(r"\[dot\]|\(dot\)", ".", normalized)
    normalized = re.sub(r"\\+u([0-9a-f]{4})", lambda m: chr(int(m[1], 16)), normalized)
    for value in (text, normalized):
        for i, rule in enumerate(RULES, 1):
            match = rule.search(value)
            if match:
                raise Blocked(i, line + value.count("\n", 0, match.start()))
    for match in re.finditer("[a-z0-9]{5,}", normalized.casefold()):
        word = match[0].encode()
        for n in (5, 6, 7, 8, 10, 12):
            for j in range(len(word) - n + 1):
                if hashlib.sha256(word[j:j+n]).hexdigest()[:24] in BLOCKED:
                    raise Blocked(5, line + normalized.count("\n", 0, match.start()))


def scan_values(value, line=1):
    if isinstance(value, dict):
        for k, v in value.items():
            scan(k + ":", line)
            scan_values(v, line)
    elif isinstance(value, list):
        for v in value:
            scan_values(v, line)
    elif isinstance(value, str):
        scan(value, line)


def audit(site):
    if site.is_symlink():
        raise Blocked(0, 0)
    for path in site.iterdir():
        scan(path.name)
        if path.is_symlink():
            raise Blocked(0, 0)
        if path.is_dir():
            audit(path)
        else:
            text = path.read_text(encoding="utf-8-sig")
            scan(text)
            if path.suffix.lower() == ".json":
                data = decode(text)
                # Locate escaped tokens on the physical source line before recursion.
                for line, source in enumerate(text.splitlines(), 1):
                    for token in re.finditer(r'"(?:[^"\\]|\\.)*"', source):
                        suffix = ":" if source[token.end():].lstrip().startswith(":") else ""
                        scan(decode(token[0]) + suffix, line)
                scan_values(data)


def read(path):
    return decode(path.read_text(encoding="utf-8-sig"))


def config(row, batch):
    return (row["backend"], row["model"], row["precision"], str(row["threads"]),
            row["seq_len"], row[batch])


def project(results):
    digest = read(results / "real_20261227/digest.json")
    expected = {config(d, "batch"): d for d in digest}
    if len(expected) != 80 or len(digest) != 80:
        raise ValueError()
    records = {}
    for backend, folder, count in (("cpu", "227428", 48), ("dcu", "132965307", 32)):
        start = len(records)
        for path in (results / "raw" / backend / folder).glob("*.json"):
            run = read(path)
            if run["synthetic_mock_demo"] is not False:
                raise ValueError()
            for r in run["records"]:
                key = config(r, "batch_size")
                d = expected.pop(key)
                model = {"minilm": "MiniLM", "resnet18": "ResNet-18"}[r["model"]]
                size = r["seq_len"]
                if model == "MiniLM":
                    if type(size) is not int or size not in (32, 128, 256) or r["input_shape"] is not None:
                        raise ValueError()
                elif size is None and r["input_shape"] == [3, 224, 224]:
                    size = "3x224x224"
                else:
                    raise ValueError()
                cpu = backend == "cpu"
                if (r["backend"] != backend or type(r["batch_size"]) is not int
                        or r["batch_size"] not in (1, 4, 16, 64)
                        or type(r["threads"]) is not int
                        or r["threads"] not in ((8, 16, 32) if cpu else (1,))
                        or r["precision"] not in (("fp32",) if cpu else ("fp32", "fp16"))):
                    raise ValueError()
                timing, parity = r["end_to_end"], r["parity"]
                metrics = (timing["p50_ms"], timing["p95_ms"], parity["max_abs_diff"],
                           parity["min_cosine_sim"], r["peak_device_mem_mib"])
                ref = tuple(d[k] for k in ("e2e_p50", "e2e_p95", "max_diff", "cos", "vram_mib"))
                if (parity["non_finite_count"] != 0 or d["non_finite"] != 0 or metrics != ref
                        or any(type(v) not in (int, Decimal, type(None)) for v in metrics + ref)):
                    raise ValueError()
                records[key] = dict(model=model, seq_len_or_input_shape=size,
                                    batch_size=r["batch_size"], device=backend.upper(),
                                    precision=r["precision"].upper(), threads=r["threads"] if cpu else None,
                                    runtime_env_key="env-01" if cpu else "env-02",
                                    baseline_version="v1", p50_ms=metrics[0], p95_ms=metrics[1],
                                    max_abs_diff=metrics[2], cos=metrics[3], vram_mib=metrics[4])
        if len(records) - start != count:
            raise ValueError()
    return [dict(record_id=f"R{i:03}", **records[k]) for i, k in enumerate(sorted(records), 1)]


def embed_records(page, text):
    """Refresh only the JSON block, escaping HTML raw-text end tags."""
    marker = '<script id="bench-data" type="application/json">'
    if page.count(marker) != 1:
        raise ValueError("Expected one benchmark data block")
    head, tail = page.split(marker)
    _, end, rest = tail.partition("</script>")
    if not end:
        raise ValueError("Unclosed benchmark data block")
    return head + marker + "\n" + text.replace("<", r"\u003c") + end + rest


def run():
    site = Path("site")
    try:
        audit(site)
        rows = project(Path("results"))
        for i, row in enumerate(rows, 2):
            scan_values(row, i)
        text = "[\n" + ",\n".join(map(encode, rows)) + "\n]\n"
        scan(text)
        scan_values(decode(text))
        index = site / "index.html"
        page = embed_records(index.read_text(encoding="utf-8"), text)
        css = Path(__file__).with_name("tokens.css").read_text(encoding="utf-8")
        scan(page)
        scan(css)
        atomic_write(site / "data/records.json", text)
        atomic_write(index, page)
        atomic_write(site / "tokens.css", css)
        audit(site)
    except Blocked as exc:
        print(exc, file=sys.stderr)
        return 2
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, RecursionError):
        print("R0 L0", file=sys.stderr)
        return 2
    print(f"{len(rows)} records")
    return 0
