"""Measure streaming teacher on the same truncated valid audio as students."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from inworld.voice_isolation import isolator

home = Path.home()
a = home / "artifacts/student-v3"
m = isolator.VoiceIsolator.load(
    str(home / "repos/voice-isolator/models/denoiser_realtime.safetensors"),
    device="cuda",
    mode="streaming",
    precision="fp16",
)
rows = []


def rms(x):
    return float(np.mean(x * x) ** 0.5)


def si(y, x):
    y = y - y.mean()
    x = x - x.mean()
    p = (x @ y) / (x @ x + 1e-8) * x
    z = y - p
    return float(10 * np.log10((p @ p + 1e-8) / (z @ z + 1e-8)))


for group in ["mt", "edges"]:
    root = home / f"datasets/v2/generated_{group}/valid"
    files = sorted((root / "noisy").glob("*snr*.wav" if group == "mt" else "*.wav"))
    for i in range(0, len(files), 16):
        batch = files[i : i + 16]
        xs = [sf.read(f, dtype="float32")[0][:95744] for f in batch]
        for f, x, y in zip(
            batch, xs, m.isolate_many(xs, 48000, output_sample_rate=48000)
        ):
            if not np.isfinite(y).all():
                m.precision = "fp32"
                y = m.isolate(x, 48000, output_sample_rate=48000)
                m.precision = "fp16"
            assert np.isfinite(y).all()
            y = y / max(1.0, float(abs(y).max()))
            r = {"group": group, "file": f.name}
            for k, folder in [
                ("si", "clean"),
                ("early", "clean_early"),
                ("dry", "clean_dry"),
            ]:
                ref = sf.read(root / folder / f.name, dtype="float32")[0][: len(x)]
                if group == "mt":
                    r[k] = si(y, ref)
                    r[k + "_gain"] = r[k] - si(x, ref)
                elif k == "si":
                    r.update(err=rms(y - ref), peak=float(abs(y).max()))
                    if "pause" in f.name:
                        r["pause_rms"] = rms(y[ref == 0])
            rows.append(r)
assert len(rows) == 112
(a / "metrics/teacher-stream.jsonl").write_text(
    "".join(json.dumps(r) + "\n" for r in rows)
)
