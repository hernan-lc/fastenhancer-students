"""Only the fresh Fase A bank and complete p232 dev are used for evaluation."""

import os
from pathlib import Path

import numpy as np

from scripts.fase_a import evaluate as ev
from scripts.fase_a.data import OUT
from scripts.v3.common import paths, read, write

SEED = 73160429
CACHE = Path(os.environ["ITER_CACHE"])
PHASE = Path.home() / "artifacts/fase-a"
V9 = Path.home() / "artifacts/student-v9/medium-speech-v9.pth"
ev.SEED = SEED


def pairs():
    noisy, clean = paths["p232"]
    files = sorted(p.name for p in noisy.glob("*.wav"))
    assert files and files == sorted(p.name for p in clean.glob("*.wav"))
    for name in files:
        assert name.startswith("p232_")
        x, t = (read(folder / name, hop=None) for folder in (noisy, clean))
        assert x.shape == t.shape and np.isfinite([x, t]).all()
        yield name, x, t


if __name__ == "__main__":
    data = ev.bank()
    write(OUT / "valid.json", [r for r, x in data])
    np.save(CACHE / "vi-in.npy", np.stack([x[k] for r, x in data for k in ev.KINDS]))
    write(
        OUT / "p232.json",
        [{"file": name, "frames": len(x), "si": ev.si(x, t)} for name, x, t in pairs()],
    )
