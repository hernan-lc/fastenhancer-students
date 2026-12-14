"""Static interpolation in state space. Inference remains one standard Medium."""

import sys

import torch

from scripts.fase_a.data import OUT
from scripts.iter_final.bank import V9, write
from scripts.v3.common import state


def blend(percent):
    assert 0 < percent < 100
    name = f"mix{percent}"
    base, trained = state(V9), state(OUT / "mixed.pth")
    assert base.keys() == trained.keys()
    weights = {}
    for key, end in trained.items():
        start = base[key]
        assert end.shape == start.shape and start.dtype == end.dtype
        weights[key] = torch.lerp(start, end, percent / 100) if end.is_floating_point() else end
        assert torch.isfinite(weights[key]).all()
    torch.save(weights, OUT / (name + ".pth"))
    write(OUT / (name + ".weights.json"), {"mixed": percent / 100, "v9": (100 - percent) / 100})


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        blend(int(arg))
