"""Inventory the exact read-only dependencies and make a self-contained source tree."""
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import scipy
import soundfile
import torch

from scripts.fase_a.audit import sha
from scripts.fase_a.data import OUT, ROOT
from scripts.iter2.bank import BASE, SEED, bank, graph
from scripts.v3.common import paths, write

REV = "c432ae664235cda977b864f9f6e17e35c1be03ae"


def audit():
    vi = Path.home() / "repos/voice-isolator"
    files = [BASE, bank.V9, *(graph(tag) for tag in ("mix90", "v9", "rts")),
             vi / "models/denoiser_realtime.safetensors",
             vi / "src/inworld/voice_isolation/isolator.py",
             Path("configs/fastenhancer_48khz/m.yaml")]
    for split in ("train", "valid"):
        for kind in ("clean", "noise", "rir"):
            files.append(ROOT / "manifests" / kind / (split + ".jsonl"))
    files.extend(p for folder in paths["p232"] for p in sorted(folder.glob("p232_*.wav")))
    data = dict(base=REV, bank_seed=SEED, python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda, onnx=onnx.__version__,
                onnxruntime=onnxruntime.__version__, numpy=np.__version__,
                scipy=scipy.__version__, soundfile=soundfile.__version__,
                cpu=next(line.split(":")[1].strip()
                         for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")),
                gpu=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    text=True).strip(),
                external={str(p): sha(p) for p in files},
                temporary={f: sha(bank.CACHE / f)
                           for f in ("hashes.npy", "labels.npy", "vi-in.npy", "vi-out.npy")})
    assert int((bank.CACHE/"ready").read_text()) == 70000
    write(OUT / "inputs.json", data)


def package():
    # Only the winning pair ships. Retain per-file scores and parity for each finalist.
    summary = json.loads((OUT / "summary.json").read_text())
    assert "ONNX SHA256" in (OUT / "verify.log").read_text()
    for name in ("sala75", "sala90", "equilibrio", "voz"):
        if name == summary["selected"]:
            continue
        for ext in ("onnx", "pth"):
            binary = OUT / (name + "." + ext)
            if binary.exists():
                assert sha(binary) == summary["finalists"][name]["sha256"][ext]
                binary.unlink()
    files = [Path(f) for f in ["LICENSE", "losses.py", "configs/fastenhancer_48khz/m.yaml",
                               "scripts/v3/common.py", "scripts/export_onnx.py",
                               "scripts/streaming.py", "scripts/stream_reference.py"]]
    for folder in ["scripts/iter2", "scripts/iter_final", "scripts/fase_a", "models",
                   "functional", "optim", "utils", "wrappers"]:
        files.extend(p for p in Path(folder).rglob("*") if p.suffix in (".py", ".sh"))
    for p in files:
        dest = OUT / p
        dest.parent.mkdir(exist_ok=True, parents=True)
        if p.resolve() != dest.resolve():
            shutil.copyfile(p, dest)
    manifest = OUT / "MANIFEST.json"
    hashes = {str(p.relative_to(OUT)): dict(sha256=sha(p), bytes=p.stat().st_size)
              for p in sorted(OUT.rglob("*")) if p.is_file() and p != manifest}
    total = sum(r["bytes"] for r in hashes.values())
    write(manifest, dict(base=REV, algorithm="sha256", files=hashes))
    assert total + manifest.stat().st_size < 2_000_000_000
    for k, r in json.loads(manifest.read_text())["files"].items():
        assert sha(OUT / k) == r["sha256"]
    print(len(hashes), total + manifest.stat().st_size, "bytes, SHA-256 OK")


if __name__ == "__main__":
    audit() if sys.argv[1] == "audit" else package()
