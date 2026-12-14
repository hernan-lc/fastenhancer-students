import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from inworld.voice_isolation import isolator

out = Path.home() / "artifacts/student-v3"
old = Path.home() / "datasets/v2/distill_mixtures_train"
assert sys.argv[1] in ("probe", "label")
probe = sys.argv[1] == "probe"
src = old / "valid_teacher_noisy" if probe else out / "work/noisy"
dst = old / "valid_teacher_clean" if probe else out / "work/teacher"
if not probe:
    dst.mkdir(exist_ok=True)
model = isolator.VoiceIsolator.load(
    str(Path.home() / "repos/voice-isolator/models/denoiser_realtime.safetensors"),
    device="cuda",
    precision="fp16",
    mode="streaming",
)
isolator.STREAM_BATCH = 16
scores = []
start = time.time()
for i in range(7680 if probe else 8192, 7744 if probe else 16384, 16):
    files = [f"distill_{j:06}.wav" for j in range(i, i + 16)]
    if not probe:
        files = [f for f in files if not (dst / f).exists()]
        if not files:
            continue
        while not (src / files[-1]).exists():
            time.sleep(1)
    xs = [sf.read(src / f, dtype="float32")[0] for f in files]
    for f, y in zip(files, model.isolate_many(xs, 48000, output_sample_rate=48000)):
        if not np.isfinite(y).all() and not probe:
            model.precision = "fp32"
            y = model.isolate(xs[files.index(f)], 48000, output_sample_rate=48000)
            model.precision = "fp16"
            print("fp32", f, flush=True)
            (out / "work" / (f + ".fp32")).touch()
        assert np.isfinite(y).all() and len(y) == 95744
        y = y / max(1.0, float(abs(y).max()))
        if probe:
            ref = sf.read(dst / f)[0]
            rms = lambda x: float(np.mean(x * x) ** 0.5)
            scores.append(
                {
                    "file": f,
                    "rms": rms(ref),
                    "error": rms(y - ref),
                    "snr": 20 * np.log10((rms(ref) + 1e-10) / (rms(y - ref) + 1e-10)),
                }
            )
        else:
            sf.write(dst / ("tmp" + f), y, 48000, subtype="PCM_16")
            (dst / ("tmp" + f)).replace(dst / f)
    if i % 128 == 0 or probe:
        print(i, time.time() - start, flush=True)
if probe:
    (out / "metrics/probe.json").write_text(json.dumps(scores, indent=2))
    print(
        np.percentile([r["snr"] for r in scores if r["rms"] > 0.001], [0, 10, 50, 90]),
        max(r["error"] for r in scores),
    )
