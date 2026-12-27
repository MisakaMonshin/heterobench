"""Portable, finite JSON. Unknown fields and malformed measurements fail closed."""

from __future__ import annotations

import json
import math
import os
import re
import socket
from dataclasses import asdict, dataclass, field, fields
from functools import cache
from pathlib import Path
from types import UnionType
from typing import TypeVar, get_args, get_origin, get_type_hints

_Model = TypeVar("_Model", bound="JsonModel")

_PRIVATE = {"user", "username", "hostname", "host", "home", "account", "queue",
            "nodename", "computername", "fqdn", "userprofile"}
_HOME = re.compile(r"(?i)(?:[a-z]:)?[\\/](?:home|users)[\\/][^\\/\s]+|/root\b")
_LABEL = re.compile(r"(?i)\b(user(?:name)?|host(?:name)?|account|queue)\s*[:=]\s*[^\s,;]+")
_LOGIN = re.compile(r"[\w.+-]+@[\w.-]+")


def sanitize(value):
    """Strip identity fields, home prefixes, login strings and local identifiers."""
    names = {os.getenv(k) for k in ("USER", "USERNAME", "LOGNAME", "COMPUTERNAME", "HOSTNAME")}
    try:
        names.add(socket.gethostname())
    except OSError:
        pass
    names.update(n.split(".")[0] for n in list(names) if n)
    tokens = [re.escape(n) for n in names if n]
    pattern = re.compile(r"(?<![\w-])(?:" + "|".join(tokens) + r")(?![\w-])", re.I) if tokens else None
    homes = [os.getenv(k) for k in ("HOME", "USERPROFILE") if os.getenv(k)]

    def clean(item):
        if isinstance(item, dict):
            return {k: "[redacted]" if k.lower().replace("_", "") in _PRIVATE else clean(v)
                    for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, str):
            for home in homes:
                if len(home) > 3:
                    item = re.sub(re.escape(home), "~", item, flags=re.I)
            item = _HOME.sub("~", item)
            item = _LOGIN.sub("[redacted]", _LABEL.sub("[redacted]", item))
            if pattern:
                item = pattern.sub("[redacted]", item)
        return item

    return clean(value)


@cache
def _types(cls):
    return get_type_hints(cls)


def _decode(kind, value):
    args = get_args(kind)
    if get_origin(kind) is UnionType:
        return None if value is None else _decode(args[0], value)
    if get_origin(kind) is list and isinstance(value, list):
        return [_decode(args[0], v) for v in value]
    if get_origin(kind) is dict and isinstance(value, dict):
        return {k: _decode(args[1], v) for k, v in value.items()}
    if isinstance(kind, type) and issubclass(kind, JsonModel):
        return kind.from_dict(value)
    if kind is float and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    if kind in (str, int, bool) and type(value) is kind:
        return value
    raise ValueError(f"Invalid value for {kind}")


class JsonModel:
    def to_dict(self, *, include_private=False):
        data = asdict(self)
        return data if include_private else sanitize(data)

    def save(self, path, *, include_private=False):
        save_json(path, self.to_dict(include_private=include_private), include_private=True)

    @classmethod
    def from_dict(cls: type[_Model], data) -> _Model:
        if not isinstance(data, dict) or data.keys() - {f.name for f in fields(cls)}:
            raise ValueError(f"Invalid {cls.__name__} fields")
        try:
            return cls(**{key: _decode(_types(cls)[key], v) for key, v in data.items()})
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid or missing {cls.__name__} fields") from exc

    @classmethod
    def load(cls: type[_Model], path) -> _Model:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_json(path, data, *, include_private=False):
    payload = data if include_private else sanitize(data)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                          encoding="utf-8", newline="\n")


@dataclass
class ProbeReport(JsonModel):
    os: str = "unknown"
    cpu_model: str = "unknown"
    logical_cores: int | None = None
    physical_cores: int | None = None
    ram_gib: float | None = None
    python_version: str = ""
    torch_version: str | None = None
    cuda_version: str | None = None
    hip_version: str | None = None
    dtk_version: str | None = None
    accelerator_available: bool = False
    device_name: str | None = None
    vram_gib: float | None = None
    smi_versions: dict[str, str] = field(default_factory=dict)
    smoke: dict[str, str] = field(default_factory=lambda: dict.fromkeys(
        ("fp32", "fp16", "bf16"), "SKIPPED"))
    stop_rule: str = "SKIPPED"
    rocm_path: str | None = None
    bf16_supported: bool | None = None
    probe_errors: dict[str, str] = field(default_factory=dict)


@dataclass
class ParityRecord(JsonModel):
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float
    min_cosine_sim: float
    allclose_1e4: bool
    allclose_1e3: bool
    non_finite_count: int

    def __post_init__(self):
        if min(self.max_abs_diff, self.mean_abs_diff, self.rmse, self.non_finite_count) < 0:
            raise ValueError("Negative error or count")


@dataclass
class TimingStats(JsonModel):
    p50_ms: float
    p95_ms: float
    mean_ms: float
    std_ms: float
    throughput_samples_s: float

    def __post_init__(self):
        vals = (self.p50_ms, self.p95_ms, self.mean_ms, self.std_ms, self.throughput_samples_s)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Non-finite timing statistics")
        if min(self.p50_ms, self.mean_ms, self.throughput_samples_s) <= 0 or (
                self.p95_ms < self.p50_ms or self.std_ms < 0):
            raise ValueError("Invalid timing statistics")


@dataclass
class BenchmarkRecord(JsonModel):
    model: str
    backend: str
    batch_size: int
    threads: int
    precision: str
    model_only: TimingStats
    end_to_end: TimingStats
    seq_len: int | None = None
    input_shape: list[int] | None = None
    peak_host_rss_mib: float | None = None
    peak_device_mem_mib: float | None = None
    parity: ParityRecord | None = None

    def __post_init__(self):
        if self.backend not in ("cpu", "cuda", "dcu") or min(self.batch_size, self.threads) < 1:
            raise ValueError("Invalid backend, batch or threads")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("Invalid precision")
        if self.model == "minilm" and self.input_shape is None and 1 <= (self.seq_len or 0) <= 512:
            return
        if self.model == "resnet18" and self.seq_len is None and self.input_shape == [3, 224, 224]:
            return
        raise ValueError("Invalid model or input dimensions")

    def timing(self, mode):
        if mode not in ("model_only", "end_to_end"):
            raise ValueError("Unknown timing mode")
        return getattr(self, mode)

    @property
    def model_only_ms(self):
        return self.model_only.p50_ms

    @property
    def end_to_end_ms(self):
        return self.end_to_end.p50_ms

    @property
    def h2d_d2h_overhead_ms(self):
        return max(0.0, self.end_to_end_ms - self.model_only_ms) if self.backend != "cpu" else 0.0


@dataclass
class BenchmarkRun(JsonModel):
    records: list[BenchmarkRecord]
    probe: ProbeReport = field(default_factory=ProbeReport)
    synthetic_mock_demo: bool = False
    weights_source: str = "synthetic"
    seed: int = 42
    warmup: int = 10
    iters: int = 100
    weights_digest: str | None = None

    def __post_init__(self):
        if self.weights_source not in ("synthetic", "local") or self.warmup < 0 or self.iters < 1:
            raise ValueError("Invalid run metadata")
        if not self.records:
            raise ValueError("Empty run")


@dataclass
class CrossoverEntry(JsonModel):
    model: str
    seq_len: int | None
    input_shape: list[int] | None
    precision: str
    metric_mode: str
    classification: str
    discrete_batch_size: int | None = None
    interpolated_batch_size: float | None = None
    overlap_batches: list[int] = field(default_factory=list)


@dataclass
class RecommendationResult(JsonModel):
    optimal: BenchmarkRecord | None
    rationale: str
    alternatives: list[BenchmarkRecord]
    metric_mode: str
    synthetic_mock_demo: bool = False
