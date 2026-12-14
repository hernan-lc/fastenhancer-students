"""Screen static states on both development sets in fp32; export finalists separately."""
import json
import os
import sys
from time import monotonic

import numpy as np
import torch

from scripts.fase_a.data import END, OUT, rms
from scripts.fase_a.evaluate import level, si
from scripts.iter2.bank import BASE, active_level, bank
from scripts.iter_final.data import CACHE
from scripts.fase_a.layout import optimize
from scripts.stream_reference import aligned
from scripts.v3.common import model, state, write


def path(tag):
    if tag == "mix90":
        return BASE
    if tag == "v9":
        return bank.V9
    return CACHE / (tag + ".pth")


def blend(a, b, pct):
    assert 0 < pct < 100
    left, right = state(path(a)), state(path(b))
    assert left.keys() == right.keys()
    weights = {}
    for k, y in right.items():
        x = left[k]
        assert x.dtype == y.dtype and x.shape == y.shape
        weights[k] = torch.lerp(x, y, pct / 100) if y.is_floating_point() else y
        assert torch.isfinite(weights[k]).all()
    return weights


def prepare(spec):
    if "," not in spec:
        return spec
    a, b, p = spec.split(",")
    name = f"{a}-{b}-{p}"
    weights = blend(a, b, int(p))
    torch.save(weights, path(name))
    write(OUT / (name + ".weights.json"), {a: (100-int(p))/100, b: int(p)/100})
    return name


@torch.no_grad()
def evaluate(name, cases, dry):
    net = optimize(model("medium", path(name))).cuda().eval()

    def run(xs):
        width = max(map(len, xs))
        batch = np.stack([np.pad(x, (0, width - len(x))) for x in xs])
        wave = aligned(net, torch.from_numpy(batch).cuda()).cpu().numpy()
        assert np.isfinite(wave).all()
        return [y[:len(x)] for y, x in zip(wave, xs, strict=True)]

    bs = int(os.environ.get("SCREEN_BATCH", "4"))
    rows = []
    for j in range(0, len(cases), bs):
        part = cases[j:j+bs]
        ys = run([xs["room"] for _, xs in part])
        for y, (r, xs) in zip(ys, part, strict=True):
            e = END + r["p"]
            rows.append(dict(i=r["i"], tail=rms(y[e+4800:e+24000]),
                             voice=level(y[:e], xs["room"][:e]),
                             active=active_level(r, xs, y), peak=float(abs(y).max()),
                             clip=int((abs(y) >= 1).sum())))
    scores = []
    for j in range(0, len(dry), bs):
        part = dry[j:j+bs]
        ys = run([x for _, x, _ in part])
        for y, (f, _, t) in zip(ys, part, strict=True):
            scores.append(dict(file=f, si=si(y, t), peak=float(abs(y).max()),
                               clip=int((abs(y) >= 1).sum())))
    assert len(rows) == 140 and len(scores) == 393
    stats = dict(name=name, tail=np.mean([r["tail"] for r in rows]),
                 voice=np.mean([r["voice"] for r in rows]),
                 active=np.mean([r["active"] for r in rows]),
                 p232=np.mean([r["si"] for r in scores]),
                 clip=sum(r["clip"] for r in rows + scores),
                 peak=max(r["peak"] for r in rows + scores))
    write(OUT / (name + ".screen.json"), dict(stats=stats, room=rows, p232=scores))
    return stats


if __name__ == "__main__":
    cases = bank.ev.bank()
    assert [r for r, _ in cases] == json.loads((OUT / "valid.json").read_text())
    dry = sorted(bank.pairs(), key=lambda f: len(f[1]))
    for spec in sys.argv[1:]:
        start = monotonic()
        print(evaluate(prepare(spec), cases, dry), round(monotonic()-start, 1), flush=True)
