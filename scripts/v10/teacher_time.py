"""Run in the Voice Isolator venv, using the same p232 order as v6/timing."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from inworld.voice_isolation import isolator

root = Path(os.environ["V"])
weights = Path.home() / "repos/voice-isolator/models/denoiser_realtime.safetensors"
assert len(os.sched_getaffinity(0)) == torch.get_num_threads() == 1
model = isolator.VoiceIsolator.load(str(weights), device="cpu", mode="streaming", precision="fp32")
rows = [r for r in map(json.loads, (root/"valid.jsonl").open()) if r["group"] == "p232"][:10]
times = {}
for i, r in enumerate(rows):
    folder = next(iter(r["hashes"]))
    assert Path(folder).name == "noisy_testset_wav"
    path = Path(folder) / r["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == r["hashes"][folder]
    x, sr = sf.read(path, dtype="float32")
    start = time.perf_counter()
    y = model.isolate(x, sr, output_sample_rate=sr)
    elapsed = time.perf_counter() - start
    assert np.isfinite(y).all() and y.shape == x.shape
    if i:
        times[r["file"]] = elapsed*sr/len(x)
    print(i, elapsed, flush=True)
values = list(times.values())
result = dict(rtfs=times, cpu=next(iter(os.sched_getaffinity(0))), median=np.median(values),
              p95=np.percentile(values, 95), size=weights.stat().st_size, torch=torch.__version__,
              weights=hashlib.sha256(weights.read_bytes()).hexdigest())
(root/"metrics/vi.timing.json").write_text(json.dumps(result, indent=2))
