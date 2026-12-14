"""Run in the VI environment. Read weights only. Leave output unscaled."""
import os
from pathlib import Path

import numpy as np
from inworld.voice_isolation import isolator

root = Path(os.environ.get("FASE_A_DIR", Path.home() / "artifacts/fase-a"))
weights = Path.home() / "repos/voice-isolator/models/denoiser_realtime.safetensors"
model = isolator.VoiceIsolator.load(str(weights), device="cuda", mode="streaming", precision="fp16")
isolator.STREAM_BATCH = 8
xs = np.load(root/"vi-in.npy", mmap_mode="r")
ys = np.empty_like(xs)
for i in range(0, len(xs), 8):
    batch = list(xs[i:i+8].copy())
    for j, y in enumerate(model.isolate_many(batch, 48000, output_sample_rate=48000)):
        if not np.isfinite(y).all():
            print("fp32", i+j, flush=True)
            model.precision = "fp32"
            y = model.isolate(batch[j], 48000, output_sample_rate=48000)
            model.precision = "fp16"
        assert np.isfinite(y).all() and y.shape == batch[j].shape
        ys[i+j] = y
    assert j == len(batch)-1
    print(i+len(batch), flush=True)
np.save(root/"vi-out.npy", ys)
