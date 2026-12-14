"""Freeze the room bank before training, and use the original streaming scorer."""
import json
import sys
from pathlib import Path

import numpy as np

from scripts.fase_a.data import END, OUT
from scripts.iter_final import evaluate as ev
from scripts.iter_final import bank
from scripts.streaming import Stream

SEED = 82161214
bank.SEED = bank.ev.SEED = SEED
BASE = Path.home() / "artifacts/iter-final/mix90.pth"
original = ev.graph
score = bank.ev.score


def graph(name):
    return BASE.with_suffix(".onnx") if name == "mix90" else original(name)


def active_level(r, xs, y):
    power = np.mean(xs["dry"].reshape(-1, 1920)**2, axis=1)
    active = np.repeat(power > power.max() * 10**(-2.5), 1920)
    active[END + r["p"]:] = False
    assert active.any()
    return bank.ev.level(y[active], xs["room"][active])


def score_with_active(r, xs, ys):
    return dict(score(r, xs, ys), active=active_level(r, xs, ys[0]))


def supplement(name):
    """Backfill runs started with the historical scoring function."""
    path = OUT / (name + ".scores.json")
    rows = json.loads(path.read_text())
    run = Stream(graph(name)) if name != "input" else lambda x: x
    for row, (r, xs) in zip(rows, bank.ev.bank(), strict=True):
        y = run(xs["room"])
        end = END + r["p"]
        assert row["voice"] == bank.ev.level(y[:end], xs["room"][:end])
        row["active"] = active_level(r, xs, y)
    bank.write(path, rows)


if __name__ == "__main__":
    ev.graph = graph
    bank.ev.score = score_with_active
    if sys.argv[1] == "prepare":
        data = bank.ev.bank()
        bank.write(OUT / "valid.json", [r for r, x in data])
        np.save(bank.CACHE / "vi-in.npy", np.stack([x[k] for r, x in data for k in bank.ev.KINDS]))
        bank.write(OUT / "p232.json", [
            dict(file=name, frames=len(x), si=bank.ev.si(x, t)) for name, x, t in bank.pairs()
        ])
    elif sys.argv[1] == "supplement":
        supplement(sys.argv[2])
    else:
        ev.evaluate(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
