"""Separate adjustment of BN buffers from interpolation of learned weights."""

import torch
from common import state, w

for size in ["tiny", "base"]:
    base = state(w / f"{size}-v2.pth")
    for epoch in (1, 3):
        name = f"{size}-hybrid-{epoch}-half"
        ft = state(w / f"{name}.pth")
        buffers = [
            k
            for k in ft
            if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ]
        assert buffers
        for k in buffers:
            ft[k] = base[k]
        torch.save({"model": ft}, w / f"{name}-bn.pth")
