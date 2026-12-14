"""Control output drift on speech while adapting the Tiny sequence model."""

import torch
import numpy as np
from grid import path, evaluate
from common import model
from adapt import crops


def fit():
    torch.manual_seed(481)
    m = model("tiny", path("tiny-v2")).cuda().eval()
    for module in m.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.train()
    for key, p in m.named_parameters():
        p.requires_grad_(key.startswith("rf"))
    anchor = model("tiny", path("tiny-v2")).cuda().eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad],
        lr=1e-5,
        betas=(0.9, 0.99),
        fused=True,
    )
    data = crops()
    for j in range(128):
        batch = data[j * 32 : j * 32 + 32]
        x = torch.tensor(np.stack([r[1] for r in batch]), device="cuda")
        ref = anchor(x)[0]
        for i, (r, _, _, offset) in enumerate(batch):
            if r["case"] in ("noise_only", "silence"):
                ref[i] = 0
            elif r["case"] == "pause_mix":
                a, b = r["pause"]
                ref[i, max(0, a - offset) : max(0, b - offset)] = 0
            elif r["case"] == "clean_only":
                ref[i] = torch.lerp(ref[i], x[i], 0.1)
        opt.zero_grad(set_to_none=True)
        z = m(x)[0]
        loss = ((z - ref).square().mean(1) / (x.square().mean(1) + 1e-5)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if j + 1 in (32, 64, 128):
            name = f"tiny-anchor{j+1}"
            torch.save({"model": m.state_dict()}, path(name))
            yield name


if __name__ == "__main__":
    evaluate(fit(), True)
