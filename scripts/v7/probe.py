"""Deterministic quick screen, identical clips for both arms."""
import sys

import numpy as np
import torch
from common import model
from measure import dataset, signals, root, score, summarize
from stream_reference import aligned


@torch.no_grad()
def probe(name, rows, folder="screen"):
    m = model("medium", root / "work" / (name + ".pth")).eval().cuda()
    outputs = []
    for i in range(0, len(rows), 3):
        batch = rows[i:i+3]
        x = np.zeros((len(batch), len(batch[-1][1][0])), np.float32)
        for j, (_, xs) in enumerate(batch):
            x[j, :len(xs[0])] = xs[0]
        ys = aligned(m, torch.from_numpy(x).cuda()).cpu().numpy()
        assert np.isfinite(ys).all()
        for (r, xs), y in zip(batch, ys):
            outputs.append(score(r["group"], r["file"], xs, y))
    summarize(name, outputs, root / folder)


if __name__ == "__main__":
    rows = []
    for group, stride in (("p232", 6), ("mt", 3), ("edges", 1)):
        subset = [r for r in dataset() if r["group"] == group][::stride]
        rows.extend((r, signals(r)) for r in subset)
    rows.sort(key=lambda item: len(item[1][0]))
    for name in sys.argv[1:]:
        probe(name, rows)
