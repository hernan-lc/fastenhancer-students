"""A separate centered PyTorch diagnostic, never used for checkpoint selection."""
import json

import numpy as np
import torch
from common import model, write
from evaluate_pairs import si_sdr
from measure import root, dataset, signals, metrics
from stream_reference import aligned


@torch.no_grad()
def compare(name):
    m = model(name, root / (name + ".pth")).eval().cuda()
    h = m.stft.hop_size
    rows = []
    for r in dataset():
        if r["group"] != "p232":
            continue
        x, ref = signals(r)
        length = len(x) // h * h
        inp = torch.from_numpy(x[:length][None]).cuda()
        row = dict(file=r["file"], samples=length)
        for mode in ("reflect", "constant", "aligned"):
            m.stft.pad_mode = "reflect" if mode == "reflect" else "constant"
            y = aligned(m, inp) if mode == "aligned" else m(inp)[0]
            assert y.shape == inp.shape
            row[mode] = float(si_sdr(y[0].cpu().numpy(), ref[:length]))
        rows.append(row)
    dest = metrics / (name + ".phase.jsonl")
    dest.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    summary = {}
    for mode in ("reflect", "constant", "aligned"):
        values = [r[mode] for r in rows]
        summary[mode] = dict(mean=float(np.mean(values)), p5=float(np.percentile(values, 5)))
    write(metrics / (name + ".phase.json"), summary)
    print(name, summary, flush=True)


for size in ("medium", "large"):
    compare(size)
