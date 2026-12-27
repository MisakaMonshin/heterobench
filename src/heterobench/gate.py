"""Strict same-configuration regression checks."""
import json
import math
import os
import re
import sys
import tempfile
from decimal import Decimal, DecimalException, MAX_EMAX, MIN_EMIN, localcontext
from pathlib import Path

FIELDS = ("model", "seq_len_or_input_shape", "batch_size", "device",
          "precision", "threads", "runtime_env_key")
OPS = {"p50_ms": "rel_le", "p95_ms": "rel_le", "max_abs_diff": "le", "cos": "ge"}


class Invalid(ValueError):
    def __init__(self, code="SCHEMA", key=None, metric=None):
        super().__init__(code)
        self.error = dict(code=code, key=key, metric=metric)


def unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise Invalid("DUPLICATE")
        obj[k] = v
    return obj


def number(token):
    value = Decimal(token)
    if not math.isfinite(float(token)) or not value.is_finite():
        raise Invalid("NON_FINITE")
    if not any(c in token for c in ".eE"):
        return int(value)
    return value if value else Decimal(0)


def decode(text):
    return json.loads(text, object_pairs_hook=unique, parse_int=number,
                      parse_float=number, parse_constant=number)


def encode(obj):
    """Emit Decimal as JSON numbers without a binary float round trip."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return "[" + ", ".join(map(encode, obj)) + "]"
    if isinstance(obj, dict):
        return "{" + ", ".join(json.dumps(k) + ": " + encode(v)
                               for k, v in obj.items()) + "}"
    return json.dumps(obj, allow_nan=False)


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                      encoding="utf-8", newline="\n")
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def label(v):
    return isinstance(v, str) and bool(v.strip())


def positive(v):
    return type(v) is int and v > 0


def validate_key(values):
    if not isinstance(values, list) or len(values) != 7:
        raise Invalid()
    model, size, batch, device, precision, threads, env = values
    shape = isinstance(size, str) and re.fullmatch(r"[1-9][0-9]*(x[1-9][0-9]*)+", size)
    if not (label(model) and (positive(size) or shape) and positive(batch)
            and device in ("CPU", "DCU") and precision in ("FP32", "FP16")
            and (positive(threads) if device == "CPU" else threads is None)
            and label(env)):
        raise Invalid()
    return tuple(values)


def table(doc, role):
    policy = role == "policy_id"
    fields = {"schema_version", role, "rules"} if policy else {"version", "records"}
    if not isinstance(doc, dict) or doc.keys() != fields:
        raise Invalid()
    if policy and (type(doc["schema_version"]) is not int or doc["schema_version"] != 1):
        raise Invalid()
    rows = doc["rules" if policy else "records"]
    if not label(doc[role if policy else "version"]) or not isinstance(rows, list):
        raise Invalid()
    if not rows:
        raise Invalid("MISSING_POLICY" if policy else "SCHEMA")
    result, ids = {}, set()
    expected = {"key", "limits"} if policy else {*FIELDS, "record_id", "metrics"}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != expected:
            raise Invalid()
        key = validate_key(row["key"] if policy else [row[f] for f in FIELDS])
        rid = row.get("record_id")
        if not policy and not label(rid):
            raise Invalid(key=key)
        if key in result or (not policy and rid in ids):
            raise Invalid("DUPLICATE", key)
        ids.add(rid)
        values = row["limits" if policy else "metrics"]
        if not isinstance(values, dict) or (policy and not values):
            raise Invalid(key=key)
        for metric, v in values.items():
            if metric not in OPS:
                raise Invalid(key=key, metric=metric)
            if v is None and not policy:
                raise Invalid("MISSING_METRIC", key, metric)
            if type(v) not in (int, Decimal) or not (-1 <= v <= 1 if metric == "cos" else v >= 0):
                raise Invalid(key=key, metric=metric)
            if role == "baseline_version" and OPS[metric] == "rel_le" and not v:
                raise Invalid(key=key, metric=metric)
        result[key] = row
    return result


def relative(b, c, limit, key, metric):
    b, c, limit = map(Decimal, (b, c, limit))
    # Avoid expanding arbitrarily large exponent gaps into huge integers.
    gap = c.adjusted() - b.adjusted()
    if not c or gap < -14:
        return True, Decimal(-1)
    if gap > 309:
        raise Invalid("NON_FINITE", key, metric)
    with localcontext() as ctx:
        ctx.Emin, ctx.Emax = MIN_EMIN, MAX_EMAX
        # Keep every digit of both C-B and B*limit, including aligned zeros.
        ctx.prec = len(b.as_tuple().digits) + max(len(c.as_tuple().digits) + abs(gap) + 1,
                                                  len(limit.as_tuple().digits))
        delta = c - b
        passed = delta <= b * limit
        ctx.prec = 12
        observed = delta / b
    if not math.isfinite(float(observed)):
        raise Invalid("NON_FINITE", key, metric)
    return passed, observed


def compare(base, cand, rules):
    left, right = base.keys() - cand.keys(), cand.keys() - base.keys()
    if left and right:
        raise Invalid("INCOMPATIBLE")
    if left or right:
        raise Invalid("MISSING_ROW", next(k for k in (base if left else cand) if k in (left or right)))
    if base.keys() != rules.keys():
        raise Invalid("MISSING_POLICY", next(k for k in base | rules if (k in base) != (k in rules)))
    for key, rule in rules.items():
        for metric in rule["limits"]:
            if any(metric not in side[key]["metrics"] for side in (base, cand)):
                raise Invalid("MISSING_METRIC", key, metric)

    checks = []
    for key, rule in rules.items():
        for metric, limit in sorted(rule["limits"].items()):
            b, c = (side[key]["metrics"][metric] for side in (base, cand))
            op = OPS[metric]
            observed = c
            if op == "rel_le":
                passed, observed = relative(b, c, limit, key, metric)
            else:
                passed = c >= limit if op == "ge" else c <= limit
            checks.append(dict(key=key, baseline_id=base[key]["record_id"],
                               candidate_id=cand[key]["record_id"], metric=metric,
                               op=op, baseline=b, candidate=c, observed=observed,
                               limit=limit, status="PASS" if passed else "FAIL",
                               reason="OK" if passed else "THRESHOLD"))
    return checks


def run(args):
    report = dict(schema_version=1, status="INVALID", exit_code=2,
                  baseline_version=None, candidate_version=None, policy_id=None,
                  checks=[], errors=[])
    tables = []
    for role, path in zip(("baseline_version", "candidate_version", "policy_id"),
                          (args.baseline, args.candidate, args.policy)):
        try:
            doc = decode(Path(path).read_text(encoding="utf-8-sig"))
            if isinstance(doc, dict):
                ident = doc.get("policy_id" if role == "policy_id" else "version")
                if label(ident):
                    report[role] = ident
            tables.append(table(doc, role))
        except Invalid as exc:
            report["errors"].append(exc.error)
        except OSError as exc:
            missing = role == "policy_id" and isinstance(exc, FileNotFoundError)
            report["errors"].append(Invalid("MISSING_POLICY" if missing else "IO").error)
        except (ValueError, RecursionError, DecimalException):
            report["errors"].append(Invalid().error)
    if not report["errors"]:
        try:
            checks = compare(*tables)
            fail = any(c["status"] == "FAIL" for c in checks)
            report.update(status="FAIL" if fail else "PASS", exit_code=int(fail), checks=checks)
        except Invalid as exc:
            report["errors"].append(exc.error)
        except DecimalException:
            report["errors"].append(Invalid("NON_FINITE").error)
    if args.out is not None:
        try:
            atomic_write(args.out, encode(report) + "\n")
        except (OSError, ValueError):
            report.update(status="INVALID", exit_code=2, checks=[])
            report["errors"].append(Invalid("IO").error)
    for error in report["errors"]:
        print(error["code"], file=sys.stderr)
    print(encode(report) if args.json else
          f"{report['status']} | {len(report['checks'])} checks | {len(report['errors'])} errors")
    return report["exit_code"]
