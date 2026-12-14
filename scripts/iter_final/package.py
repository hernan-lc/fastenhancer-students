"""Index actual dependencies, copy sources and seal the artifact tree."""

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import scipy
import soundfile
import torch

from scripts.fase_a.audit import manifest, sha
from scripts.fase_a.data import OUT, ROOT
from scripts.iter_final.bank import CACHE, PHASE, V9, paths, write


def audit():
    vi = Path.home() / "repos/voice-isolator"
    files = [
        V9,
        V9.with_suffix(".onnx"),
        PHASE / "rts.onnx",
        PHASE / "dry.onnx",
        vi / "models/denoiser_realtime.safetensors",
        vi / "src/inworld/voice_isolation/isolator.py",
        Path("configs/fastenhancer_48khz/m.yaml"),
    ]
    for split in ("train", "valid"):
        for kind in ("clean", "noise", "rir"):
            files.append(ROOT / "manifests" / kind / (split + ".jsonl"))
    files.extend(p for folder in paths["p232"] for p in sorted(folder.glob("p232_*.wav")))
    inputs = {
        "base": "7a5622574c2bd389dffea1bf2a0a33069f5ef9ca",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "onnxruntime": onnxruntime.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "soundfile": soundfile.__version__,
        "cpu": next(
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "external": {str(p): sha(p) for p in files},
        "temporary": {f: sha(CACHE / f) for f in ["hashes.npy", "labels.npy", "vi-out.npy"]},
    }
    write(OUT / "inputs.json", inputs)


def package():
    files = [
        "LICENSE",
        "losses.py",
        "configs/fastenhancer_48khz/m.yaml",
        "scripts/v3/common.py",
        "scripts/export_onnx.py",
        "scripts/streaming.py",
        "scripts/stream_reference.py",
    ]
    for folder in [
        "scripts/iter_final",
        "scripts/fase_a",
        "models",
        "functional",
        "optim",
        "utils",
        "wrappers",
    ]:
        files.extend(str(p) for p in Path(folder).rglob("*") if p.suffix in (".py", ".sh"))
    for f in files:
        dest = OUT / f
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f, dest)
    manifest()


if __name__ == "__main__":
    audit() if sys.argv[1] == "audit" else package()
