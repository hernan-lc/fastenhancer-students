"""GPU evaluation with the causal time grid, used only to shortlist states."""
import sys

import numpy as np
import torch
from common import model
from measure import dataset, signals, root, metrics, score, summarize
from stream_reference import aligned

work = root / "work"


@torch.no_grad()
def evaluate(name, rows):
    outputs = []
    if name == "vi":
        for r, xs in rows:
            y = np.load(work / "vi" / (r["group"] + r["file"] + ".npy"))
            assert y.shape == xs[0].shape and np.isfinite(y).all()
            outputs.append(score(r["group"], r["file"], xs, y))
        summarize(name, outputs, metrics)
        return
    size = name.split("-")[0]
    m = model(size, (root if size == name else work) / (name + ".pth")).eval().cuda()
    width = 2 if size == "large" else (4 if "div" in name else 8)
    for i in range(0, len(rows), width):
        batch = rows[i:i+width]
        x = np.zeros((len(batch), len(batch[-1][1][0])), np.float32)
        for j, (_, xs) in enumerate(batch):
            x[j, :len(xs[0])] = xs[0]
        ys = aligned(m, torch.from_numpy(x).cuda()).cpu().numpy()
        assert np.isfinite(ys).all()
        for (r, xs), y in zip(batch, ys):
            outputs.append(score(r["group"], r["file"], xs, y))
    summarize(name, outputs, root / "screen")


if __name__ == "__main__":
    (root / "screen").mkdir(exist_ok=True)
    rows = [(r, signals(r)) for r in dataset() if r["group"] != "teacher"]
    rows.sort(key=lambda item: len(item[1][0]))
    for name in sys.argv[1:]:
        evaluate(name, rows)
