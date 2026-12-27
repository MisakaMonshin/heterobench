#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
# Opt in on a connected login node only. Compute jobs never run this helper.
case "${HETEROBENCH_WEIGHTS_SOURCE:-synthetic}" in
    synthetic) echo 'No downloads needed for --weights-source synthetic'; exit ;;
    local) ;;
    *) echo 'Expected synthetic or local' >&2; exit 2 ;;
esac
if [[ -n ${HETEROBENCH_TORCH_MODULE:-} ]]; then
    module load "$HETEROBENCH_TORCH_MODULE"
fi
if ! "${HETEROBENCH_PYTHON_BIN:-python3}" -B - "${HETEROBENCH_WEIGHTS_DIR:-weights}" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
from torchvision.models import ResNet18_Weights
import torch

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
snapshot_download("sentence-transformers/all-MiniLM-L6-v2",
                  local_dir=str(root / "minilm"),
                  allow_patterns=["*.json", "model.safetensors", "vocab.txt"])
state = ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
torch.save(state, root / "resnet18.pth")
PY
then
    echo 'Cache incomplete. Set HETEROBENCH_WEIGHTS_SOURCE=synthetic before submission.' >&2
    exit 1
fi
