"""Replay training only. Keep a mono float crop with full convolution history."""
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scripts.v11.direct import corr, render
from common import sha
from generate import synthesize, mixer, src

root = Path(os.environ["V"])
base = Path(os.environ["B"])
data = root.parent / "student-v10/train.jsonl"
assert sha(data) == "3a31de0f8314d5ffaa9a2cff6133bcd52df20bd90815cb5e1f46099949d0a07c"
rows = {r["index"]: r for r in map(json.loads, data.open())}
original = mixer.scaling_while_avoiding_clipping


def capture(scale, clean, noise, noisy):
    peak = torch.stack([v.abs().amax(1) for v in (clean, noise, noisy)]).amax(0)
    capture.gain = scale.flatten().clamp(max=mixer.clipping_threshold / peak)
    out = original(scale, clean, noise, noisy)
    assert torch.equal(out[2], noisy * capture.gain[:, None])
    return out


mixer.scaling_while_avoiding_clipping = capture


def prepare(start):
    samples, noise, mix = synthesize(start)
    out = []
    for j, s in enumerate(samples):
        r = rows[start+j]
        if r["case"] not in ("speech_noise", "pause_mix"):
            continue
        name = r["file"]
        path = base/"targets"/name
        assert sha(path) == r["original"] and sha(src/name) == r["sha256"]
        (room, old) = sf.read(path, dtype="float32")[0].T
        x = sf.read(src/name, dtype="float32")[0]
        assert abs(x-mix[j].numpy()).max() < 3.2e-5
        assert np.array_equal(room, (mix[j]-noise[j]).numpy())
        assert np.array_equal(old, s["clean"].numpy())
        h = s["rir"].numpy()
        gain = float(capture.gain[j])
        dry, direct, p = render(old, h, gain)
        a = r["start"]
        target = root/"targets"/name
        sf.write(target, dry[a:a+48000], 48000, subtype="FLOAT")
        row = dict(file=name, sha256=sha(target), peak=p, gain=gain, reverb=r["reverb"])
        if r["reverb"] and start < 8704:
            n = 1 << (len(old)+len(h)-2).bit_length()
            late = np.fft.irfft(np.fft.rfft(old.astype(float), n)*np.fft.rfft(h-direct, n), n)
            isolated = room-late[:len(old)]*gain
            row.update(old_room=corr(old, room), new_room=corr(dry, room),
                       old_mix=corr(old, x), new_mix=corr(dry, x), room_mix=corr(room, x),
                       old_direct=corr(old, isolated), new_direct=corr(dry, isolated),
                       residual=float(abs(isolated-dry).max()))
        out.append(row)
    return out


if __name__ == "__main__":
    (root/"train.jsonl").write_bytes(data.read_bytes())
    with mp.Pool(5) as pool, (root/"alignment.jsonl").open("w") as f:
        for i, block in enumerate(pool.imap(prepare, range(8192, 16384, 32))):
            for row in block:
                print(json.dumps(row, allow_nan=False), file=f)
            print(i+1, flush=True)
