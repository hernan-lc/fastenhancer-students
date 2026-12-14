"""Short RF-only adaptation from scale75 or v4 with frozen output targets."""

import json
import torch
from common import model
from run_model import work, checked, out
from search import inputs, screen
from pairs import records


def fit(local=False):
    torch.manual_seed(481)
    batches = inputs()["uniform"]
    meta = {r["index"]: r for r, x, y in records()}
    rows = [
        meta[r["index"]]
        for r in json.loads((out / "uniform.json").read_text())["inputs"]
    ]
    anchor = (
        model("base", checked("work/base-v2.pth")).eval().cuda().requires_grad_(False)
    )
    m = (
        model(
            "base", checked("work/base-rf.pth") if local else work / "base-scale75.pth"
        )
        .eval()
        .cuda()
    )
    if local:
        stable = (
            model("base", checked("work/base-rf.pth"))
            .eval()
            .cuda()
            .requires_grad_(False)
        )
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    for k, t in m.named_parameters():
        t.requires_grad_(k.startswith("rf"))
    opt = torch.optim.AdamW(
        [t for t in m.parameters() if t.requires_grad], lr=5e-6, betas=(0.9, 0.99)
    )
    for epoch in range(1 if local else 2):
        for j, x in enumerate(batches):
            y = anchor(x)[0]
            if local:
                y = torch.lerp(stable(x)[0], y, 0.25)
            for i, r in enumerate(rows[32 * j : 32 * j + 32]):
                if r["case"] in ("noise_only", "silence"):
                    y[i] = 0
                elif r["case"] == "pause_mix":
                    a, b = r["pause"]
                    y[i, a:b] = 0
            opt.zero_grad(set_to_none=True)
            loss = ((m(x)[0] - y).square().mean(1) / (x.square().mean(1) + 1e-5)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        yield ("base-local" if local else f"base-anchor{16*(epoch+1)}"), m.state_dict()


if __name__ == "__main__":
    import sys

    screen(fit("local" in sys.argv))
