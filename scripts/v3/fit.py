"""Train successive quarters as teacher labels become available."""

import json
import math
import sys
import time

import numpy as np
import torch
from common import a, init, model, old, read, w
from torch.nn import functional as F

seed = 6351
jobs = {
    "tiny-hybrid": 0.000065,
    "base-hybrid": 0.00005,
    "base-copy": 0.00005,
    "small-hybrid": 0.00016,
}
batch = 32
length = 96 * 512


def shard(q):
    xs = []
    ys = []
    cases = []
    records = list(map(json.loads, (a / "old.jsonl").open()))[1920 * q : 1920 * (q + 1)]
    for start in range(8192 + q * 2048, 8192 + (q + 1) * 2048, 32):
        records.extend(map(json.loads, (w / f"{start}.jsonl").open()))
    assert len(records) == 3968
    for r in records:
        f = r["file"]
        v2 = r["index"] < 7680
        xs.append(read((old / "train_noisy" if v2 else w / "noisy") / f))
        ys.append(read((old / "train_clean" if v2 else w / "teacher") / f))
        cases.append({"clean_only": 1, "noise_only": 2, "silence": 2}.get(r["case"], 0))
    return xs, ys, cases


def fit(name, data, epoch, q):
    torch.manual_seed(seed)
    size, variant = name.split("-")
    base = init(size, "pub" if size == "small" else "v2")
    m = model(size, base).cuda().train()
    for module in m.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.momentum = 0.01
    opt = torch.optim.AdamW(
        m.parameters(), lr=jobs[name], betas=(0.9, 0.99), weight_decay=0.01, fused=True
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    resume = w / (name + ".resume")
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if (ck["epoch"], ck["q"]) >= (epoch, q):
            return
        assert (ck["epoch"], ck["q"]) == ((epoch, q - 1) if q else (epoch - 1, 3))
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
    else:
        assert epoch == 1 and q == 0
    rng = np.random.default_rng(seed + epoch * 100 + q)
    xs, ys, cases = data
    order = rng.permutation(len(xs))
    tic = time.time()
    values = []
    for j in range(0, len(order), batch):
        step = (epoch - 1) * 496 + q * 124 + j // batch
        opt.param_groups[0]["lr"] = (
            jobs[name]
            * min(1, (step + 1) / 40)
            * (0.65 + 0.35 * math.cos(math.pi * min(step / 1488, 1)))
        )
        inp = []
        ref = []
        for i in order[j : j + batch]:
            offset = int(rng.integers(0, len(xs[i]) - length + 1))
            cut = slice(offset, offset + length)
            x = xs[i][cut]
            y = ys[i][cut]
            if variant == "hybrid":
                if cases[i] == 1:
                    y = x
                if cases[i] == 2:
                    y = np.zeros_like(x)
            inp.append(x)
            ref.append(y)
        x = torch.from_numpy(np.stack(inp)).cuda()
        y = torch.from_numpy(np.stack(ref)).cuda()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            z, s = m(x)
            t = m.stft(y)
            mag = F.mse_loss(
                torch.linalg.vector_norm(s, dim=-1), torch.linalg.vector_norm(t, dim=-1)
            )
            loss = (
                0.3 * mag
                + 0.2 * F.mse_loss(s, t)
                + 0.3 * F.mse_loss(m.stft(z), t)
                + 0.5 * F.l1_loss(z, y)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        values.append(loss.detach())
    mean = torch.stack(values).mean().item()
    assert math.isfinite(mean) and scaler.get_scale() > 0
    print(
        name,
        epoch,
        q,
        mean,
        time.time() - tic,
        scaler.get_scale(),
        torch.cuda.max_memory_allocated() / 1e9,
        flush=True,
    )
    if q == 3 and epoch in (1, 3):
        torch.save({"model": m.state_dict()}, w / f"{name}-{epoch}.pth")
    tmp = resume.with_suffix(".part")
    torch.save(
        {
            "model": m.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "q": q,
        },
        tmp,
    )
    tmp.replace(resume)


if __name__ == "__main__":
    cache = {}
    for epoch in range(1, int(sys.argv[1]) + 1):
        for q in range(4):
            if q not in cache:
                while not (
                    w / f"teacher/distill_{8192 + 2048 * (q + 1) - 1:06}.wav"
                ).exists():
                    time.sleep(2)
                cache[q] = shard(q)
            for name in jobs:
                if name == "base-copy" and epoch > 1:
                    continue
                fit(name, cache[q], epoch, q)
            torch.cuda.empty_cache()
