"""Re-render Voice Isolator on dev/valid without a peak limiter."""
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from inworld.voice_isolation import isolator

root = Path(os.environ["V"])
weights = Path.home() / "repos/voice-isolator/models/denoiser_realtime.safetensors"
model = isolator.VoiceIsolator.load(str(weights), device="cuda", mode="streaming", precision="fp16")
isolator.STREAM_BATCH = 16
dest = root / "work/vi"
dest.mkdir(exist_ok=True)
rows = list(map(json.loads, (root / "valid.jsonl").open()))
rows = [r for r in rows if r["group"] != "teacher"]


def path(r):
    return Path(next(iter(r["hashes"]))) / r["file"]


rows.sort(key=lambda r: sf.info(path(r)).frames)
for i in range(0, len(rows), 16):
    batch = rows[i:i+16]
    xs = [sf.read(path(r), dtype="float32")[0] for r in batch]
    ys = model.isolate_many(xs, 48000, output_sample_rate=48000)
    for r, x, y in zip(batch, xs, ys, strict=True):
        if not np.isfinite(y).all():
            print("fp32", r["file"], flush=True)
            model.precision = "fp32"
            y = model.isolate(x, 48000, output_sample_rate=48000)
            model.precision = "fp16"
        assert np.isfinite(y).all() and x.shape == y.shape
        np.save(dest / (r["group"] + r["file"]), y)
    print(i, flush=True)
