"""Synchronized inference benchmarking runner and cross-backend parity checks."""

from __future__ import annotations

import math
import statistics
import time
from typing import Any, Sequence

from .probe import run_probe
from .schema import (
    BenchmarkRecord,
    BenchmarkRun,
    ParityRecord,
    TimingStats,
)
from .workloads import (
    build_minilm_torch,
    build_resnet18_torch,
    build_torch_inputs,
    compute_weights_digest,
    mock_latencies_ms,
    mock_output_vector,
)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_timing_stats(samples_ms: Sequence[float], batch_size: int) -> TimingStats:
    if not samples_ms or batch_size < 1:
        raise ValueError("samples_ms must be non-empty and batch_size >= 1")
    clean = [max(1e-6, float(x)) for x in samples_ms]
    s = sorted(clean)
    p50 = _percentile(s, 50.0)
    p95 = max(p50, _percentile(s, 95.0))
    mean = float(statistics.fmean(clean))
    std = float(statistics.pstdev(clean)) if len(clean) > 1 else 0.0
    throughput = float(batch_size) / (mean / 1000.0)
    return TimingStats(
        p50_ms=round(p50, 4),
        p95_ms=round(p95, 4),
        mean_ms=round(mean, 4),
        std_ms=round(std, 4),
        throughput_samples_s=round(throughput, 3),
    )


def check_parity(ref_flat: Sequence[float], target_flat: Sequence[float]) -> ParityRecord:
    """Compare target backend flattened float outputs against CPU FP32 reference."""
    if len(ref_flat) != len(target_flat) or not ref_flat:
        raise ValueError("Parity vectors must be non-empty and equal length")

    non_finite = 0
    abs_diffs: list[float] = []
    sq_diffs: list[float] = []
    dot = 0.0
    norm_r = 0.0
    norm_t = 0.0

    for r_raw, t_raw in zip(ref_flat, target_flat):
        r = float(r_raw)
        t = float(t_raw)
        if not (math.isfinite(r) and math.isfinite(t)):
            non_finite += 1
            continue
        d = abs(t - r)
        abs_diffs.append(d)
        sq_diffs.append(d * d)
        dot += r * t
        norm_r += r * r
        norm_t += t * t

    if not abs_diffs:
        return ParityRecord(
            max_abs_diff=float(non_finite),
            mean_abs_diff=float(non_finite),
            rmse=float(non_finite),
            min_cosine_sim=0.0,
            allclose_1e4=False,
            allclose_1e3=False,
            non_finite_count=non_finite,
        )

    max_abs = max(abs_diffs)
    mean_abs = sum(abs_diffs) / len(abs_diffs)
    rmse = math.sqrt(sum(sq_diffs) / len(sq_diffs))
    denom = math.sqrt(norm_r) * math.sqrt(norm_t)
    cos = 1.0 if denom == 0.0 else max(-1.0, min(1.0, dot / denom))

    return ParityRecord(
        max_abs_diff=round(max_abs, 8),
        mean_abs_diff=round(mean_abs, 8),
        rmse=round(rmse, 8),
        min_cosine_sim=round(cos, 8),
        allclose_1e4=(non_finite == 0 and max_abs <= 1e-4),
        allclose_1e3=(non_finite == 0 and max_abs <= 1e-3),
        non_finite_count=non_finite,
    )


def _host_rss_mib() -> float | None:
    try:
        import resource  # POSIX only

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(ru / 1024.0, 2)
    except Exception:
        return None


def _configure_threads(torch_mod: Any, threads: int) -> None:
    torch_mod.set_num_threads(threads)
    try:
        torch_mod.set_num_interop_threads(1)
    except RuntimeError:
        # The inter-op pool can only be configured once per process.
        pass


def _cuda_autocast(torch_mod: Any, dtype: Any):
    if callable(getattr(torch_mod, "autocast", None)):
        return torch_mod.autocast("cuda", dtype=dtype)
    return torch_mod.cuda.amp.autocast(dtype=dtype)


def _sync_if_needed(torch_mod: Any, device: str) -> None:
    if device != "cpu":
        torch_mod.cuda.synchronize()


def _flatten_output(tensor_out: Any) -> list[float]:
    return [float(x) for x in tensor_out.detach().float().cpu().reshape(-1).tolist()[:4096]]


def run_benchmark(
    *,
    backend: str,
    model: str,
    batches: Sequence[int] = (1, 4, 16, 64),
    seq_lens: Sequence[int] = (32, 128, 256),
    threads: Sequence[int] = (1, 8),
    precisions: Sequence[str] = ("fp32",),
    warmup: int = 10,
    iters: int = 100,
    weights_source: str = "synthetic",
    weights_path: str | None = None,
    seed: int = 42,
    mock_role: str | None = None,
) -> BenchmarkRun:
    """Execute benchmark matrix on cpu, dcu, cuda, or deterministic mock backend."""
    if backend not in ("cpu", "dcu", "cuda", "mock"):
        raise ValueError(f"Unsupported backend: {backend}")
    if model not in ("minilm", "resnet18"):
        raise ValueError(f"Unsupported model: {model}")
    if weights_source not in ("synthetic", "local"):
        raise ValueError(f"Unsupported weights_source: {weights_source}")

    effective_seq_lens: list[int | None] = (
        [int(s) for s in seq_lens] if model == "minilm" else [None]
    )
    input_shape = None if model == "minilm" else [3, 224, 224]
    digest = compute_weights_digest(weights_source, model, seed, weights_path)

    # Deterministic mock backend (pure stdlib, zero torch required)
    if backend == "mock":
        target_backend = mock_role or ("dcu" if list(threads) == [1] else "cpu")
        if target_backend not in ("cpu", "cuda", "dcu"):
            raise ValueError(f"Invalid mock_role: {target_backend}")
        probe = run_probe(run_smoke=False)
        probe.stop_rule = "SYNTHETIC_MOCK_DEMO"
        records: list[BenchmarkRecord] = []
        for prec in precisions:
            for t in threads:
                for sl in effective_seq_lens:
                    for bs in batches:
                        m_s, e_s, rss, dev_mem = mock_latencies_ms(
                            model=model,
                            backend=target_backend,
                            batch_size=int(bs),
                            seq_len=sl,
                            threads=int(t),
                            precision=prec,
                            iters=iters,
                        )
                        ref_vec = mock_output_vector(model, "cpu", int(bs), sl, "fp32", seed=seed)
                        tgt_vec = mock_output_vector(model, target_backend, int(bs), sl, prec, seed=seed)
                        parity = check_parity(ref_vec, tgt_vec)
                        records.append(
                            BenchmarkRecord(
                                model=model,
                                backend=target_backend,
                                batch_size=int(bs),
                                threads=int(t),
                                precision=prec,
                                model_only=compute_timing_stats(m_s, int(bs)),
                                end_to_end=compute_timing_stats(e_s, int(bs)),
                                seq_len=sl,
                                input_shape=input_shape,
                                peak_host_rss_mib=rss,
                                peak_device_mem_mib=dev_mem if target_backend != "cpu" else None,
                                parity=parity,
                            )
                        )
        return BenchmarkRun(
            records=records,
            probe=probe,
            synthetic_mock_demo=True,
            weights_source=weights_source,
            seed=seed,
            warmup=warmup,
            iters=iters,
            weights_digest=digest,
        )

    # Real PyTorch execution path
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Backend '{backend}' requires PyTorch (`pip install 'heterobench[torch]'`). "
            "Use `--backend mock` for torch-free CI/demo runs."
        ) from exc

    _configure_threads(torch, int(threads[0]))
    probe = run_probe(run_smoke=True)
    device = "cpu" if backend == "cpu" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested backend '{backend}' but torch.cuda.is_available() is False. "
            "Run `heterobench probe` to diagnose HIP/DTK/CUDA availability."
        )

    dtype_names = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
    records = []
    current_threads = int(threads[0])
    for prec in precisions:
        dtype = getattr(torch, dtype_names[prec])
        for t in threads:
            if int(t) != current_threads:
                current_threads = int(t)
                torch.set_num_threads(current_threads)
            cpu_ref_model = (
                build_minilm_torch(torch, weights_source=weights_source, weights_path=weights_path, seed=seed)
                if model == "minilm"
                else build_resnet18_torch(torch, weights_source=weights_source, weights_path=weights_path, seed=seed)
            )
            tgt_model = (
                cpu_ref_model
                if backend == "cpu" and prec == "fp32"
                else (
                    build_minilm_torch(torch, weights_source=weights_source, weights_path=weights_path, seed=seed)
                    if model == "minilm"
                    else build_resnet18_torch(torch, weights_source=weights_source, weights_path=weights_path, seed=seed)
                ).to(device=device, dtype=dtype if model == "resnet18" else torch.float32)
            )

            for sl in effective_seq_lens:
                for bs in batches:
                    host_inputs = build_torch_inputs(torch, model, int(bs), sl, seed=seed)
                    with torch.inference_mode():
                        ref_out = cpu_ref_model(*host_inputs)
                        ref_flat = _flatten_output(ref_out)

                        def _move_inputs(inputs, dev):
                            moved = []
                            for x in inputs:
                                if x.is_floating_point() and model == "resnet18":
                                    moved.append(x.to(device=dev, dtype=dtype))
                                else:
                                    moved.append(x.to(device=dev))
                            return tuple(moved)

                        def _forward(inputs):
                            if model == "minilm" and prec != "fp32" and device != "cpu":
                                with _cuda_autocast(torch, dtype):
                                    return tgt_model(*inputs)
                            return tgt_model(*inputs)

                        staged_inputs = _move_inputs(host_inputs, device)

                        # Parity needs an untimed forward even with zero warmup.
                        for _ in range(max(1, warmup)):
                            out_w = _forward(staged_inputs)
                        _sync_if_needed(torch, device)

                        # Numerical parity check against CPU FP32 reference
                        parity = check_parity(ref_flat, _flatten_output(out_w))

                        if device != "cpu":
                            torch.cuda.reset_peak_memory_stats()

                        # 1) Model-only (pre-staged on target device)
                        model_ms: list[float] = []
                        for _ in range(iters):
                            _sync_if_needed(torch, device)
                            t0 = time.perf_counter()
                            _ = _forward(staged_inputs)
                            _sync_if_needed(torch, device)
                            model_ms.append((time.perf_counter() - t0) * 1000.0)

                        # 2) End-to-end (host -> device -> forward -> host)
                        e2e_ms: list[float] = []
                        for _ in range(iters):
                            _sync_if_needed(torch, device)
                            t0 = time.perf_counter()
                            d_in = _move_inputs(host_inputs, device)
                            d_out = _forward(d_in)
                            _ = d_out.cpu()
                            _sync_if_needed(torch, device)
                            e2e_ms.append((time.perf_counter() - t0) * 1000.0)

                        peak_dev = (
                            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
                            if device != "cpu"
                            else None
                        )
                        records.append(
                            BenchmarkRecord(
                                model=model,
                                backend=backend,
                                batch_size=int(bs),
                                threads=int(t),
                                precision=prec,
                                model_only=compute_timing_stats(model_ms, int(bs)),
                                end_to_end=compute_timing_stats(e2e_ms, int(bs)),
                                seq_len=sl,
                                input_shape=input_shape,
                                peak_host_rss_mib=_host_rss_mib(),
                                peak_device_mem_mib=peak_dev,
                                parity=parity,
                            )
                        )

    return BenchmarkRun(
        records=records,
        probe=probe,
        synthetic_mock_demo=False,
        weights_source=weights_source,
        seed=seed,
        warmup=warmup,
        iters=iters,
        weights_digest=digest,
    )
