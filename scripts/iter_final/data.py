"""Fixed composition, independent random draws keyed by step and slot."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from scripts.fase_a.data import FS, Examples, mix, read, render, rms

SEED = 73160428
STEPS = 10000
SLOTS = (
    "mix",
    "mix",
    "mix",
    "mix_cut",
    "room",
    "room_cut",
    "room_cut",
    *("dry",) * 7,
    "clean",
    "noise",
)
BATCH = len(SLOTS)
WET = 7
CACHE = Path(os.environ["ITER_CACHE"])


def digest(x):
    return hashlib.sha256(x.tobytes()).digest()


class Mixed(Examples):
    def __init__(self, teacher=False):
        super().__init__("train", SEED, FS)
        self.teacher = teacher
        if not teacher:
            self.labels = np.load(CACHE / "labels.npy", mmap_mode="r")
            self.hashes = np.load(CACHE / "hashes.npy", mmap_mode="r")
            assert self.labels.shape == (STEPS * WET, FS)

    def draw(self, index, room_hook=None):
        rng = np.random.default_rng([SEED, index])
        kind = SLOTS[index % BATCH]

        def sample(bank, history=0):
            while True:
                row = bank[rng.integers(len(bank))]
                start = int(rng.integers(int(row["seconds"] * FS) - FS))
                hist = min(start, history)
                x = read(row, start - hist, FS + hist)
                if len(x) == FS + hist and rms(x[hist:]) > 1e-5:
                    return x, hist

        db = rng.uniform(-35, -15)
        if kind == "noise":
            n, _ = sample(self.noise)
            return n * min(0.98 / abs(n).max(), 10 ** (db / 20) / rms(n)), np.zeros_like(n)
        if kind in ("clean", "dry"):
            speech, _ = sample(self.speech)
            target = speech
        else:
            ir = self.rooms[rng.integers(len(self.rooms))]
            while True:
                s, hist = sample(self.speech, len(ir[0]) - 1)
                if kind.endswith("_cut"):
                    # A controlled source stop exposes late tails within 1 s.
                    end = hist + int(rng.integers(24000, 36001))
                    if rms(s[end - 2400 : end]) < max(0.001, 0.4 * rms(s[hist:])):
                        continue
                    s[end - 240 : end] *= np.linspace(1, 0, 240)
                    s[end:] = 0
                speech, target, direct = render(s, ir, hist, FS)
                if rms(speech) > 1e-6:
                    break
        noise = sample(self.noise)[0] if kind == "dry" or kind.startswith("mix") else None
        x, _, t = mix(speech, noise, rng.uniform(-5, 20), db, target)
        if room_hook is not None and kind.startswith("room"):
            t = room_hook(s, ir, hist, direct, speech, x, t)
        assert np.isfinite(x).all() and np.isfinite(t).all()
        return x, t

    def __getitem__(self, index, room_hook=None):
        if self.teacher:
            step, slot = divmod(index, WET)
            return self.draw(step * BATCH + slot)[0]
        x, t = self.draw(index, room_hook)
        step, slot = divmod(index, BATCH)
        if slot < WET:
            j = step * WET + slot
            assert digest(x) == self.hashes[j].tobytes(), j
            label = self.labels[j].copy()
        else:
            label = np.zeros(FS, dtype=np.float16)
        return x, t, label


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    for batch in DataLoader(
        Mixed(teacher=True),
        batch_size=16,
        num_workers=4,
        sampler=range(int(sys.argv[1]), STEPS * WET),
    ):
        x = batch.numpy()
        assert x.dtype == np.float32
        sys.stdout.buffer.write(x.tobytes())
