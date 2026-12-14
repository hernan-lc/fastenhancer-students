"""Leave 0.30 dB of output headroom using only the final linear mask layer."""
import sys

import torch
from scripts.v7.train import root
from scripts.v3.common import state, model, hp
from scripts.stream_reference import aligned

gain = 10 ** (-.30 / 20)


def attenuate(weights):
    factor = gain ** hp("medium").model_kwargs.input_compression
    for key in ("dec_post.3.scale", "dec_post.3.bias"):
        weights[key] = weights[key] * factor
    return weights


@torch.no_grad()
def export(source):
    work = root / "work"
    path = work / f"{source}.pth"
    target = work / f"{source}-pad.pth"
    torch.save(attenuate(state(path)), target)
    x = torch.randn((2, 48000), generator=torch.Generator().manual_seed(7103)) * .06
    ref, actual = [aligned(model("medium", p).eval(), x) for p in (path, target)]
    torch.testing.assert_close(actual, ref * gain, atol=2e-6, rtol=1e-4)


if __name__ == "__main__":
    export(sys.argv[1])
