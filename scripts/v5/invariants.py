"""Verify the boundaries of each transformation and the materialized candidate."""

import torch
from common import state
from search import load, mix
from run_model import work


def candidate(n):
    return state(work / (n + ".pth"))


def same(a, b):
    assert a.keys() == b.keys()
    for k, t in a.items():
        assert torch.isfinite(t).all() and torch.equal(t, b[k]), k


def check():
    t = candidate("tiny-half-enc")
    same(t, mix(load("tiny-rf50"), load("tiny-shift-enc"), 0.5))
    b = candidate("base-comp")
    same(b, mix(candidate("base-local"), load("base-v2"), 0.2, "rf_block.2"))
    for source, new in [(load("tiny-v2"), t), (load("base-v2"), b)]:
        for k, x in source.items():
            if k.endswith(("running_mean", "running_var", "num_batches_tracked")) or (
                new is b and not k.startswith("rf")
            ):
                assert torch.equal(new[k], x), k
    s = mix(load("small-cal-enc"), load("small-v3"), 1, "encoder.2", True)
    small = mix(s, load("small-a4-partial50"), -0.5, "dec", True)
    same(candidate("small-front-dec"), small)
    for k, t in small.items():
        if k.endswith("running_var"):
            assert (t > 0).all(), k
    print("Regions, buffers and materialized parameters OK")


if __name__ == "__main__":
    check()
