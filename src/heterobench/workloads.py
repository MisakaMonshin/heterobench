"""Workload definitions (pure PyTorch MiniLM/ResNet-18 + stdlib deterministic mock)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any


MINILM_CONFIG = {
    "vocab_size": 30522,
    "max_position_embeddings": 512,
    "d_model": 384,
    "nhead": 12,
    "num_layers": 6,
    "dim_feedforward": 1536,
}


def compute_weights_digest(weights_source: str, model: str, seed: int, weights_path: str | None = None) -> str:
    h = hashlib.sha256()
    h.update(f"{weights_source}:{model}:{seed}".encode("utf-8"))
    if weights_source == "local" and weights_path:
        p = Path(weights_path)
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(str(p.stat().st_size).encode("utf-8"))
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix in (".pt", ".pth", ".bin", ".safetensors"):
                    h.update(child.name.encode("utf-8"))
                    h.update(str(child.stat().st_size).encode("utf-8"))
    return h.hexdigest()[:16]


def _seed_everything(torch_mod: Any, seed: int) -> None:
    torch_mod.manual_seed(seed)
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(seed)
    except Exception:
        pass


def build_minilm_torch(torch_mod: Any, *, weights_source: str = "synthetic", weights_path: str | None = None, seed: int = 42):
    """Pure torch.nn implementation matching all-MiniLM-L6-v2 dimensions (zero HF dep)."""
    nn = torch_mod.nn
    F = torch_mod.nn.functional

    class MiniLMEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = MINILM_CONFIG
            self.token_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
            self.pos_emb = nn.Embedding(cfg["max_position_embeddings"], cfg["d_model"])
            self.emb_norm = nn.LayerNorm(cfg["d_model"], eps=1e-12)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg["d_model"],
                nhead=cfg["nhead"],
                dim_feedforward=cfg["dim_feedforward"],
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            # Keep dense fixed-length batches off experimental nested HIP kernels.
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=cfg["num_layers"], enable_nested_tensor=False
            )

        def forward(self, input_ids, attention_mask):
            bsz, seq_len = input_ids.shape
            pos = torch_mod.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
            x = self.emb_norm(self.token_emb(input_ids) + self.pos_emb(pos))
            key_padding_mask = attention_mask == 0
            x = self.encoder(x, src_key_padding_mask=key_padding_mask)
            mask = attention_mask.unsqueeze(-1).to(x.dtype)
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return F.normalize(pooled, p=2, dim=-1)

    _seed_everything(torch_mod, seed)
    model = MiniLMEncoder()
    if weights_source == "local":
        _load_local_state_dict(torch_mod, model, weights_path, "minilm")
    model.eval()
    return model


def build_resnet18_torch(torch_mod: Any, *, weights_source: str = "synthetic", weights_path: str | None = None, seed: int = 42):
    """Standard pure torch.nn ResNet-18 (224x224 RGB input, 1000 classes, zero torchvision dep)."""
    nn = torch_mod.nn

    class BasicBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.downsample = None
            if stride != 1 or in_ch != out_ch:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_ch),
                )

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return self.relu(out + identity)

    class ResNet18(nn.Module):
        def __init__(self, num_classes: int = 1000) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.layer1 = self._stage(64, 64, 2, stride=1)
            self.layer2 = self._stage(64, 128, 2, stride=2)
            self.layer3 = self._stage(128, 256, 2, stride=2)
            self.layer4 = self._stage(256, 512, 2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512, num_classes)

        @staticmethod
        def _stage(in_ch: int, out_ch: int, blocks: int, stride: int):
            layers = [BasicBlock(in_ch, out_ch, stride=stride)]
            for _ in range(1, blocks):
                layers.append(BasicBlock(out_ch, out_ch, stride=1))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            x = torch_mod.flatten(self.avgpool(x), 1)
            return self.fc(x)

    _seed_everything(torch_mod, seed)
    model = ResNet18()
    if weights_source == "local":
        _load_local_state_dict(torch_mod, model, weights_path, "resnet18")
    model.eval()
    return model


def _load_local_state_dict(torch_mod: Any, model: Any, weights_path: str | None, model_name: str) -> None:
    if not weights_path:
        raise ValueError(f"--weights-path is required when --weights-source=local ({model_name})")
    p = Path(weights_path)
    if p.is_dir():
        candidates = [p / f"{model_name}.pt", p / f"{model_name}.pth", p / "pytorch_model.bin"]
        target = next((c for c in candidates if c.is_file()), None)
        if target is None:
            raise FileNotFoundError(f"No local checkpoint found for {model_name} under {p}")
    elif p.is_file():
        target = p
    else:
        raise FileNotFoundError(f"Weights path does not exist: {p}")
    state = torch_mod.load(str(target), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)


def build_torch_inputs(torch_mod: Any, model: str, batch_size: int, seq_len: int | None, seed: int = 42):
    gen = torch_mod.Generator(device="cpu").manual_seed(seed + batch_size * 17 + (seq_len or 0))
    if model == "minilm":
        if seq_len is None or not (1 <= seq_len <= 512):
            raise ValueError("minilm requires seq_len in [1, 512]")
        input_ids = torch_mod.randint(1, MINILM_CONFIG["vocab_size"], (batch_size, seq_len), generator=gen)
        attention_mask = torch_mod.ones((batch_size, seq_len), dtype=torch_mod.long)
        return (input_ids, attention_mask)
    if model == "resnet18":
        x = torch_mod.randn((batch_size, 3, 224, 224), generator=gen, dtype=torch_mod.float32)
        return (x,)
    raise ValueError(f"Unsupported model: {model}")


def mock_latencies_ms(
    *,
    model: str,
    backend: str,
    batch_size: int,
    seq_len: int | None,
    threads: int,
    precision: str,
    iters: int,
) -> tuple[list[float], list[float], float, float]:
    """Deterministic synthetic timings modeling CPU-vs-DCU crossover for tests & demo."""
    if model == "minilm":
        s = float(seq_len or 128)
        work = (s / 128.0) ** 1.35 * (batch_size ** 0.94)
        base_cpu_1t = 14.0 * work + 0.65
        base_dcu = 3.2 * (s / 128.0) ** 0.85 * (batch_size ** 0.48) + 2.4
        h2d_d2h = 0.85 + 0.045 * batch_size * (s / 128.0)
        cpu_rss = 310.0 + 3.2 * batch_size * (s / 128.0)
        dev_mem = 180.0 + 7.5 * batch_size * (s / 128.0)
    elif model == "resnet18":
        work = batch_size ** 0.96
        base_cpu_1t = 48.0 * work + 1.5
        base_dcu = 4.6 * (batch_size ** 0.56) + 2.8
        h2d_d2h = 1.4 + 0.62 * batch_size
        cpu_rss = 420.0 + 9.5 * batch_size
        dev_mem = 260.0 + 28.0 * batch_size
    else:
        raise ValueError(f"Unsupported model: {model}")

    prec_factor = {"fp32": 1.0, "fp16": 0.62, "bf16": 0.68}[precision]

    if backend == "cpu":
        # Diminishing multi-thread scaling (Amdahl-like)
        eff_speedup = 1.0 / (0.14 + 0.86 / max(1, threads))
        base_model = (base_cpu_1t / eff_speedup) * prec_factor
        transfer = 0.0
        dev_mem_out = 0.0
    else:
        base_model = base_dcu * prec_factor
        transfer = h2d_d2h * (0.75 if precision != "fp32" else 1.0)
        dev_mem_out = dev_mem * (0.68 if precision != "fp32" else 1.0)

    n = max(1, iters)
    model_samples: list[float] = []
    e2e_samples: list[float] = []
    for i in range(n):
        # Deterministic micro-jitter in [-2.5%, +4.5%]
        wave = math.sin(i * 1.7 + batch_size * 0.3 + threads * 0.11)
        tail = 0.04 if (i % 19 == 0) else 0.0
        m_ms = max(0.05, base_model * (1.0 + 0.025 * wave + tail))
        e_ms = max(m_ms, m_ms + transfer * (1.0 + 0.03 * math.cos(i * 1.3)))
        model_samples.append(m_ms)
        e2e_samples.append(e_ms)

    return model_samples, e2e_samples, round(cpu_rss, 2), round(dev_mem_out, 2)


def mock_output_vector(model: str, backend: str, batch_size: int, seq_len: int | None, precision: str, seed: int = 42) -> list[float]:
    """Generate deterministic output slice to exercise parity math without torch."""
    dim = 32
    base = [
        math.sin((seed + i * 3 + batch_size + (seq_len or 0)) * 0.17)
        for i in range(dim)
    ]
    if backend == "cpu" and precision == "fp32":
        return base
    scale = {"fp32": 2.5e-5, "fp16": 4.2e-4, "bf16": 2.1e-3}[precision]
    if model == "resnet18":
        scale *= 1.35
    return [v + scale * math.cos(i * 0.91 + 0.3) for i, v in enumerate(base)]
