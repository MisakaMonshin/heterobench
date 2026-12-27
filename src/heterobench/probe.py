"""Cross-platform hardware, PyTorch, CUDA/HIP/DTK environment probe."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .schema import ProbeReport, sanitize


def _safe_run(cmd: list[str], timeout_s: float = 5.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0 or not text:
        return None
    return text.splitlines()[0][:160]


def _detect_cpu_model() -> str:
    if os.name == "posix" and Path("/proc/cpuinfo").exists():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()[:120]
        except OSError:
            pass
    if os.name == "nt":
        proc_id = os.getenv("PROCESSOR_IDENTIFIER")
        if proc_id:
            return proc_id.strip()[:120]
    return (platform.processor() or platform.machine() or "unknown")[:120]


def _detect_ram_gib() -> float | None:
    if os.name == "posix" and Path("/proc/meminfo").exists():
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024.0 * 1024.0), 2)
        except OSError:
            pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024.0**3), 2)
        except Exception:
            return None
    return None


def _rocm_path() -> str | None:
    # Custom installation prefixes may contain site or allocation names.
    path = sanitize(os.getenv("ROCM_PATH"))
    if not path or re.fullmatch(r"/opt/(?:rocm|dtk)(?:[-_]?[0-9.]+)?/?", path):
        return path
    return "[redacted]"


def _detect_dtk_version() -> str | None:
    for env_key in ("DTK_VERSION", "ROCM_VERSION"):
        val = os.getenv(env_key)
        version = re.search(r"\d+(?:\.\d+)*", val or "")
        if version:
            return version.group()[:64]
    dtk_root = os.getenv("DTK_ROOT") or os.getenv("ROCM_PATH") or "/opt/dtk"
    for rel in (".info/version", "version"):
        p = Path(dtk_root) / rel
        if p.is_file():
            try:
                content = p.read_text(encoding="utf-8", errors="ignore").strip()
                version = re.search(r"\d+(?:\.\d+)*", content)
                if version:
                    return version.group()[:64]
            except OSError:
                pass
    m = re.search(r"dtk[-_]?(\d+\.\d+(?:\.\d+)?)", dtk_root, re.I)
    return m.group(1) if m else None


def _detect_smi_versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for tool, args in (
        ("hy-smi", ["--showdriverversion"]),
        ("rocm-smi", ["--showdriverversion"]),
        ("nvidia-smi", ["--query-gpu=driver_version", "--format=csv,noheader"]),
    ):
        line = _safe_run([tool, *args])
        if line:
            found[tool] = sanitize(line)
    return found


def _run_matmul_smoke(torch_mod: Any, device: str, precision: str, report: ProbeReport) -> str:
    dtype_name = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}[precision]
    try:
        dtype = getattr(torch_mod, dtype_name)
        a = torch_mod.ones((64, 64), device=device, dtype=dtype)
        b = torch_mod.ones((64, 64), device=device, dtype=dtype)
        c = a @ b
        if device != "cpu":
            torch_mod.cuda.synchronize()
        if not bool(torch_mod.isfinite(c).all().item()):
            report.probe_errors[precision] = "NON_FINITE"
            return "UNSUPPORTED"
        return "PASS"
    except Exception as exc:
        # Isolate each vendor kernel. Driver messages can include private paths.
        report.probe_errors[precision] = type(exc).__name__
        return "UNSUPPORTED"


def run_probe(*, run_smoke: bool = True, include_private: bool = False) -> ProbeReport:
    """Inspect host OS, CPU, memory, PyTorch, accelerator backend, and smoke tests."""
    logical = os.cpu_count()
    report = ProbeReport(
        os=f"{platform.system()} {platform.release()}",
        cpu_model=_detect_cpu_model(),
        logical_cores=logical,
        physical_cores=None,
        ram_gib=_detect_ram_gib(),
        python_version=sys.version.split()[0],
        dtk_version=_detect_dtk_version(),
        rocm_path=_rocm_path(),
        smi_versions=_detect_smi_versions(),
        smoke={"fp32": "SKIPPED", "fp16": "SKIPPED", "bf16": "SKIPPED"},
        stop_rule="SKIPPED",
    )

    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        report.probe_errors["torch"] = type(exc).__name__
        report.stop_rule = "NO_TORCH_CPU_ONLY"
        return ProbeReport.from_dict(report.to_dict(include_private=include_private))

    report.torch_version = str(getattr(torch, "__version__", "unknown"))
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    hip_ver = getattr(getattr(torch, "version", None), "hip", None)
    report.cuda_version = str(cuda_ver) if cuda_ver else None
    report.hip_version = str(hip_ver) if hip_ver else None

    accel_ok = False
    try:
        accel_ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception as exc:
        report.probe_errors["availability"] = type(exc).__name__
    report.accelerator_available = accel_ok

    target_device = "cpu"
    if accel_ok:
        target_device = "cuda"
        try:
            props = torch.cuda.get_device_properties(0)
            report.device_name = str(props.name)[:120]
            report.vram_gib = round(props.total_memory / (1024.0**3), 2)
        except Exception as exc:
            report.probe_errors["device_properties"] = type(exc).__name__
            report.device_name = "unknown-accelerator"
        # Treat the capability query as advisory. HIP may still run the kernel.
        try:
            report.bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception as exc:
            report.probe_errors["bf16_supported"] = type(exc).__name__

    if run_smoke:
        for prec in ("fp32", "fp16", "bf16"):
            report.smoke[prec] = _run_matmul_smoke(torch, target_device, prec, report)
        if report.smoke["fp32"] == "PASS":
            if accel_ok:
                report.stop_rule = (
                    "EAGER_FP32_READY"
                    if report.smoke["fp16"] == "PASS"
                    else "STOP_AT_EAGER_FP32"
                )
            else:
                report.stop_rule = "CPU_EAGER_FP32_READY"
        else:
            report.stop_rule = "STOP_SMOKE_FAILED"

    return ProbeReport.from_dict(report.to_dict(include_private=include_private))
