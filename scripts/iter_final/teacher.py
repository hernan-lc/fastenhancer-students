"""GPU streaming VI, as in Fase A. Pipe training audio from the student's env."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from inworld.voice_isolation import isolator

from scripts.iter_final.data import CACHE, FS, STEPS, WET, digest

OUT = Path(os.environ["FASE_A_DIR"])
weights = Path.home() / "repos/voice-isolator/models/denoiser_realtime.safetensors"
model = isolator.VoiceIsolator.load(str(weights), device="cuda", mode="streaming", precision="fp16")


def isolate(batch, i):
    results = model.isolate_many(batch, FS, output_sample_rate=FS)
    assert len(results) == len(batch)
    for j, y in enumerate(results):
        if not np.isfinite(y).all():
            print("fp32", i + j, flush=True)
            model.precision = "fp32"
            y = model.isolate(batch[j], FS, output_sample_rate=FS)
            model.precision = "fp16"
        assert np.isfinite(y).all() and y.shape == batch[j].shape
        yield y


def p232():
    import soundfile as sf

    folder = (
        Path.home() / "datasets/v2/processed/eval/voicebank-demand-dev-p232-48k/noisy_testset_wav"
    )
    rows = sorted(json.loads((OUT / "p232.json").read_text()), key=lambda r: r["frames"])
    isolator.STREAM_BATCH = 4
    for i in range(0, len(rows), 4):
        names = [r["file"] for r in rows[i : i + 4]]
        batch = [sf.read(folder / name, dtype="float32")[0] for name in names]
        for name, y in zip(names, isolate(batch, i), strict=True):
            np.save(CACHE / (name + ".npy"), y)
        print(i + len(names), flush=True)


def train(python):
    total = STEPS * WET
    done = CACHE / "ready"
    start = int(done.read_text()) if done.exists() else 0

    def array(name, dtype, n):
        return np.lib.format.open_memmap(
            CACHE / (name + ".npy"), mode="r+" if start else "w+", dtype=dtype, shape=(total, n)
        )

    labels = array("labels", np.float16, FS)
    hashes = array("hashes", np.uint8, 32)
    bs = isolator.STREAM_BATCH = 16
    clock = time.monotonic()
    with subprocess.Popen(
        [python, "-m", "scripts.iter_final.data", str(start)], stdout=subprocess.PIPE
    ) as proc:
        for i in range(start, total, bs):
            n = min(total - i, bs)
            x = np.frombuffer(proc.stdout.read(n * FS * 4), dtype=np.float32).reshape(n, FS).copy()
            for j, y in enumerate(isolate(list(x), i)):
                hashes[i + j] = np.frombuffer(digest(x[j]), dtype=np.uint8)
                labels[i + j] = y
            assert np.isfinite(labels[i : i + n]).all()
            if i + n in (16, 64, 128, total) or (i + n) % 512 == 0:
                labels.flush()
                hashes.flush()
                tmp = done.with_suffix(".tmp")
                tmp.write_text(str(i + n))
                tmp.replace(done)
                print(i + n, round(time.monotonic() - clock, 2), flush=True)
        assert proc.wait() == 0


if __name__ == "__main__":
    if sys.argv[1] == "p232":
        p232()
    else:
        train(sys.argv[1])
