"""Check actual label pairing, target semantics, v9 AMP approximation and gradients."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from functional import CompressedSTFT
from scripts.iter_final.train import (
    BATCH,
    DRY,
    OUT,
    V9,
    WET,
    Mixed,
    criterion,
    model,
    monitor,
    optimize,
    predict,
    rms,
    validation,
    write,
)
from scripts.streaming import Stream


def check():
    x, t, vi = next(iter(DataLoader(Mixed(), batch_size=BATCH, sampler=range(BATCH))))
    assert torch.equal(x[14], t[14]) and not t[15].any() and x[15].any()
    assert (x[DRY] != t[DRY]).any(1).all()
    assert vi[:WET].abs().amax(1).gt(0).all() and not vi[WET:].any()
    stream = Stream(V9.with_suffix(".onnx"))
    ref = np.stack([stream(u.numpy()) for u in x[DRY]])
    m = optimize(model("medium", V9)).cuda().eval()
    consistency = CompressedSTFT(1024, 320, 1024, "hann", compression=0.3).cuda()
    consistency.pad_mode = "constant"
    with torch.no_grad():
        anchor = predict(m, x[DRY].cuda())[0]
        diff = anchor.cpu().numpy() - ref
        relative = rms(diff) / rms(ref)
        assert relative < 0.02
    m.train()
    losses, _keys = criterion(m, consistency, x.cuda(), t.cuda(), vi.cuda(), anchor)
    losses.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    del losses
    result = {
        "relative_rms": relative,
        "max_abs": float(abs(diff).max()),
        "n": len(ref),
        "v9": monitor(optimize(model("medium", V9)).cuda(), validation()),
    }
    print(result)
    write(OUT / "check.json", result)


if __name__ == "__main__":
    check()
