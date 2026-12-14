"""Recover direct crops for legacy reverberant speech mixtures (spectral loss)."""
import json
import multiprocessing as mp
import random

import numpy as np
import soundfile as sf
import torch
from common import old, sha
from generate import ds, mixer
from scripts.v11.direct import render
from targets import capture, rows, root


def replay(start):
    samples = []
    for i in range(start, start+64):
        random.seed(20251212+i)
        np.random.seed(20251212+i)
        torch.manual_seed(20251212+i)
        samples.append(ds[i])
    mixer.clean_only_prob = .1
    mixer.noise_only_end = .2
    mixer.silence_end = .25
    ref, _, mix = mixer(*(torch.stack([s[k] for s in samples]) for k in ("clean", "noise", "rir")),
                        torch.tensor([s["is_reverb"] for s in samples]))
    result = []
    for j, s in enumerate(samples):
        r = rows[start+j]
        if r["case"] != "speech_noise" or not r["reverb"]:
            continue
        name = r["file"]
        for folder, value in [("train_noisy", mix[j]), ("target_orig", ref[j])]:
            err = abs(sf.read(old/folder/name, dtype="float32")[0]-value.numpy()).max()
            assert err < 1e-6, (name, folder, err)
        h = s["rir"].numpy()
        gain = float(capture.gain[j])
        dry, _, p = render(s["clean"].numpy(), h, gain)
        a = r["start"]
        target = root/"targets"/name
        sf.write(target, dry[a:a+48000], 48000, subtype="FLOAT")
        result.append(dict(file=name, sha256=sha(target), peak=p, gain=gain, reverb=True))
    return result


if __name__ == "__main__":
    with mp.Pool(3) as pool, (root/"legacy.jsonl").open("w") as f:
        for i, block in enumerate(pool.imap(replay, range(0, 7680, 64))):
            for row in block:
                print(json.dumps(row, allow_nan=False), file=f)
            print(i+1, flush=True)
