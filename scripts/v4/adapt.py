"""Paired short runs with fixed normalization and equal crops across objectives."""

import math
import numpy as np
import torch
import torch.nn.functional as F
from common import read, model
from grid import norms, path, evaluate
from pairs import records, v


def target(r, x, y, offset, mask):
    if r["case"] == "clean_only":
        return x
    if r["case"] in ("silence", "noise_only"):
        return np.zeros_like(y)
    if r["case"] == "pause_mix" and mask:
        a, b = r["pause"]
        y = y.copy()
        y[max(0, a - offset) : max(0, b - offset)] = 0
    if r["case"] == "speech_noise" and r["snr_draw"] >= 20:
        return 0.7 * y + 0.3 * x
    return y


def crops():
    rows = list(records())
    rng = np.random.default_rng(481)
    data = []
    for i in rng.permutation(len(rows))[:4096]:
        r, x, y = rows[i]
        x, y = read(x), read(y)
        offset = int(rng.integers(len(x) - 49152 + 1))
        cut = slice(offset, offset + 49152)
        data.append((r, x[cut].copy(), y[cut].copy(), offset))
    return data


def fit(size, init, mask, data):
    torch.manual_seed(481)
    name = size + "-" + init + ("-mask" if mask else "-copy")
    m = model(size, v / f"work/{size}-{init}.pth").cuda().train()
    for b in norms(m):
        b.eval()
    lr = (2e-5 if size == "tiny" else 1.5e-5) if init == "v2" else 8e-5
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.99), fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    for step in range(128):
        batch = data[32 * step : 32 * (step + 1)]
        x = torch.tensor(np.stack([row[1] for row in batch]), device="cuda")
        y = torch.tensor(np.stack([target(*row, mask) for row in batch]), device="cuda")
        opt.param_groups[0]["lr"] = (
            lr
            * min(1, (step + 1) / 12)
            * (0.65 + 0.35 * math.cos(math.pi * step / 128))
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            z, s = m(x)
            t = m.stft(y)
            loss = (
                0.3
                * F.mse_loss(
                    torch.linalg.vector_norm(s, dim=-1),
                    torch.linalg.vector_norm(t, dim=-1),
                )
                + 0.2 * F.mse_loss(s, t)
                + 0.3 * F.mse_loss(m.stft(z), t)
                + 0.5 * F.l1_loss(z, y)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step + 1 in (32, 128):
            assert math.isfinite(loss.item())
            label = f"{name}-{step+1}"
            print(label, loss.item(), scaler.get_scale(), flush=True)
            torch.save({"model": m.state_dict()}, path(label))
            yield label


def jobs():
    data = crops()
    for size in ("tiny", "base"):
        for init, mask in (("v2", True), ("v2", False), ("pub", True)):
            yield from fit(size, init, mask, data)


if __name__ == "__main__":
    evaluate(jobs(), True)
