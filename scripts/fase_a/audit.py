"""Record the external inputs and realized sample counts for the paired arms."""
import hashlib
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime
import scipy
import soundfile
import torch

from scripts.fase_a.data import OUT, V9, ROOT, rows, filters
from scripts.fase_a.train import SEED, BATCH


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def audit():
    paths = [V9, V9.with_suffix(".onnx"),
             Path.home()/"repos/voice-isolator/models/denoiser_realtime.safetensors",
             Path("configs/fastenhancer_48khz/m.yaml")]
    for k in ("clean", "noise", "rir"):
        for split in ("train", "valid"):
            paths.append(ROOT/"manifests"/k/(split+".jsonl"))
    report = {}
    rooms = rows("rir", "train")
    count, histogram = Counter(), Counter()
    for i in range(10000*BATCH):
        rng = np.random.default_rng([SEED, i])
        u = rng.random()
        j = int(rng.integers(len(rooms)))
        count["both" if u < .6 else "room" if u < .85 else "noise" if u < .95 else "clean"] += 1
        if u < .85:
            histogram[j] += 1
    for j, r in enumerate(rooms):
        h, target, p, rt = filters(r)
        report[r["link"]] = dict(n=histogram[j], p=p, rt=float(rt), same=bool((h==target).all()))
    (OUT/"rooms.json").write_text(json.dumps(report, indent=2))
    inputs = dict(base="60f9807", python=platform.python_version(), torch=torch.__version__,
                  cuda=torch.version.cuda, onnxruntime=onnxruntime.__version__, scipy=scipy.__version__,
                  soundfile=soundfile.__version__, numpy=np.__version__, train=count,
                  external={str(p):sha(p) for p in paths})
    (OUT/"inputs.json").write_text(json.dumps(inputs, indent=2))


def manifest():
    rev = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p != OUT/"MANIFEST.json")
    hashes = {str(p.relative_to(OUT)):dict(sha256=sha(p), bytes=p.stat().st_size) for p in files}
    assert sum(r["bytes"] for r in hashes.values()) < 2_000_000_000
    (OUT/"MANIFEST.json").write_text(json.dumps(dict(commit=rev, files=hashes), indent=2))


if __name__ == "__main__":
    import sys
    manifest() if "manifest" in sys.argv else audit()
