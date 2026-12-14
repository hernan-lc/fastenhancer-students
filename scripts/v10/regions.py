"""Measure release after the cut and residual on actual low-dry, live-room frames."""
import csv
import json
import sys

import numpy as np
import soundfile as sf
from controls import controls, cache
from measure import dataset, signals, Stream, metrics, root


def rms(x):
    return float(np.sqrt(np.mean(x.astype(float)**2)))


def regions(room, dry):
    def energy(x):
        return np.mean(x.reshape(-1, 480)**2, axis=1)

    d, r = energy(dry), energy(room)
    # Require a preceding active frame within 500 ms, exclude pre-speech silence.
    i = np.arange(len(d))
    age = i - np.maximum.accumulate(np.where(d > 1e-4, i, -100))
    quiet = (d < 1e-7) & (r > 1e-6)
    return [np.repeat(quiet & (age > a) & (age <= b), 480) for a, b in [(0, 10), (10, 50)]]


def measure(name, rows):
    run = None if name == "vi" else Stream(root / (name+".onnx"))
    scores = {r["file"]: r for r in map(json.loads, (metrics/(name+".jsonl")).open())
              if r["group"] != "teacher"}
    with (metrics/(name+".regions.csv")).open("w") as f:
        out = csv.writer(f)
        out.writerow(["name", "file", "window", "samples", "rms", "power"])
        for row, xs, masks in rows:
            g, file = row["group"], row["file"]
            x, room, *other = xs
            y = run(x) if run else np.load(cache / (g+file+".npy"))
            assert abs(scores[file]["out_rms"] - rms(y)) < 1e-6
            if "pause_mix" in file:
                assert not room[:24000].any() and not room[-24000:].any()
                windows = dict(pre=y[:24000], first=y[-24000:-19200], late=y[-19200:],
                               official=y[room == 0])
            else:
                windows = {key: y[mask] for key, mask in zip(("mt_first", "mt_late"), masks)}
            for key, z in windows.items():
                if len(z):
                    out.writerow([name, file, key, len(z), rms(z), rms(z)**2])
            if g != "edges" and file not in ("p232_001.wav", "valid_0000_snr-05.wav",
                                              "valid_0036_snr+10.wav"):
                continue
            waves = {name: y}
            if name == "vi":
                waves.update(input=x, ref=room)
                if other:
                    waves["dry"] = other[-1]
            for tag, wave in waves.items():
                sf.write(root/"audio"/(tag+"-"+file), wave, 48000, subtype="FLOAT")


if __name__ == "__main__":
    rows = []
    for row in dataset():
        g, f = row["group"], row["file"]
        if g == "mt" or f == "p232_001.wav" or (g == "edges" and
                ("pause_mix" in f or f.startswith(("valid_0000_", "valid_0004_", "valid_0009_", "valid_0024_")))):
            xs = signals(row)
            masks = regions(xs[1], xs[-1]) if g == "mt" else []
            if g != "mt" or any(m.any() for m in masks) or f.startswith(("valid_0000_", "valid_0036_")):
                rows.append((row, xs, masks))
    for name in sys.argv[1:] or ["vi", *controls]:
        measure(name, rows)
