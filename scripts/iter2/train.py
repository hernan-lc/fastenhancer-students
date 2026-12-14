"""Active-speech loss on clean room inputs, keeping the mixed recipe intact."""
import argparse
import json
import math
import time
from collections import Counter

import numpy as np
import torch
from scipy.signal import fftconvolve
from torch.utils.data import DataLoader

from scripts.fase_a.evaluate import level, si
from scripts.iter_final import train as recipe
from scripts.iter_final.data import BATCH, CACHE, FS, SEED, SLOTS, STEPS, WET, Mixed
from scripts.iter_final.train import (
    DRY, OUT, V9, CompressedSTFT, aligned, criterion, model, optimize,
    optimizer, predict, rms, save, write,
)
from scripts.iter2.bank import BASE, SEED as BANK_SEED

ROOM = slice(4, 7)
WINDOW = 1920
recipe.BANK_SEED = BANK_SEED


class Active(Mixed):
    def __init__(self, rt):
        super().__init__()
        self.rt = rt / 1000
        self.ready = int((CACHE / "ready").read_text())

    def __getitem__(self, index):
        # VI produces sequentially and atomically publishes its verified prefix.
        required = (index // BATCH + 1) * WET
        deadline = time.monotonic() + 300
        while self.ready < required:
            self.ready = int((CACHE / "ready").read_text())
            if self.ready < required:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"VI has {self.ready} labels, need {required}")
                time.sleep(1)
        active = np.zeros(FS // WINDOW, dtype=bool)

        def hook(s, ir, hist, direct, wet, x, target):
            # Gate by the time-aligned source, never by late energy alone.
            power = np.mean(direct.reshape(-1, WINDOW)**2, axis=1)
            active[:] = power > power.max() * 10**(-2.5)
            if self.rt == 0.15:
                return target
            h, _, p, rt = ir
            t = np.maximum(np.arange(len(h)) - p, 0) / FS
            short = (h * 10**(-3*t*max(1/self.rt - 1/rt, 0))).astype(np.float32)
            z = fftconvolve(s, short)[hist:hist + FS]
            peak = np.argmax(abs(wet))
            return z * (x[peak] / wet[peak])

        return (*super().__getitem__(index, hook), active)


def protect(y, x, active):
    def power(a):
        return a[ROOM].reshape(3, -1, WINDOW).square().mean(-1)

    ref = power(x)
    pred = power(y)
    mask = active[ROOM]
    # Relative RMS deficit, weighted by reference energy. No reward for excess.
    floor = 1e-10
    diff = (0.98 * (ref + floor).sqrt() - (pred + floor).sqrt()).relu()
    return ((mask * diff.square()).sum(1) / ((mask * ref).sum(1) + 1e-8)).sum()


@torch.no_grad()
def monitor(m, valid):
    m.eval()
    x, clean, ends, dry, targets = valid

    def forward(batch):
        return np.concatenate([aligned(m, b).cpu().numpy() for b in batch.split(4)])

    room = forward(x)
    errors = forward(clean) - clean.cpu().numpy()
    speech = forward(dry)
    m.train()
    return dict(
        tail=np.mean([rms(y[e+4800:e+24000]) for y, e in zip(room, ends)]),
        voice=np.mean([level(y[:e], a[:e]) for y, a, e in zip(room, x.cpu().numpy(), ends)]),
        clean_err=np.mean([rms(y) for y in errors]),
        p232=np.mean([si(y[:len(t)], t) for y, t in zip(speech, targets)]),
    )


def training(args):
    torch.manual_seed(SEED)
    assert 0 < args.steps <= STEPS and 0 < args.warm < args.steps
    init = V9 if args.init == "v9" else BASE
    m = optimize(model("medium", init)).cuda().train()
    frozen = optimize(model("medium", V9)).cuda().eval().requires_grad_(False)
    consistency = CompressedSTFT(1024, 320, 1024, "hann", compression=0.3).cuda()
    consistency.pad_mode = "constant"
    opt = optimizer(m, args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    log = OUT / (args.name + ".jsonl")
    path = CACHE / (args.name + ".resume")
    config = OUT / (args.name + ".config.json")
    start = 0
    settings = dict(**vars(args), train_seed=SEED, bank_seed=BANK_SEED, batch=BATCH,
                    counts={k: n * args.steps for k, n in Counter(SLOTS).items()})
    if path.exists():
        assert json.loads(config.read_text()) == settings
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["step"]
        log.write_text("".join(line + "\n" for line in log.read_text().splitlines()
                               if json.loads(line)["step"] <= start))
    else:
        assert not log.exists()
        write(config, settings)
    loader = DataLoader(Active(args.rt), batch_size=BATCH,
                        sampler=range(start*BATCH, args.steps*BATCH), num_workers=3,
                        pin_memory=True, prefetch_factor=2)
    valid = recipe.validation()

    def record(**data):
        line = json.dumps(data, allow_nan=False)
        with log.open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    if not start:
        record(step=0, **monitor(m, valid))
    clock = time.monotonic()
    losses = []
    retries = 0
    for step, batch in enumerate(loader, start + 1):
        x, t, vi, active = [a.cuda(non_blocking=True) for a in batch]
        if args.freeze_bn:
            for layer in m.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        warm = args.warm
        rate = (args.lr * step / warm if step <= warm else
                1e-6 + 0.5*(args.lr-1e-6)*(1 + math.cos(math.pi*(step-warm)/(args.steps-warm))))
        for g in opt.param_groups:
            g["lr"] = rate
        with torch.no_grad():
            anchor = predict(frozen, x[DRY])[0]
        bn = [(b, b.clone()) for b in m.buffers()]
        for attempt in range(16):
            opt.zero_grad(set_to_none=True)
            values, keys = criterion(m, consistency, x, t, vi, anchor,
                                     lambda y: {"protect": args.weight*protect(y, x, active)},
                                     anchor_weight=args.anchor)
            scaler.scale(values.sum()).backward()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
            retries += 1
            for b, old in bn:
                b.copy_(old)
        else:
            raise RuntimeError("nonfinite gradients")
        losses.append(values.detach())
        check = step % args.every == 0 or step == args.steps
        if step in (1, 5, 20) or step % 50 == 0 or check:
            means = torch.stack(losses).mean(0).cpu().tolist()
            duration = time.monotonic() - clock
            stats = monitor(m, valid) if check else {}
            record(step=step, seconds=duration/len(losses), lr=rate, loss=sum(means),
                   scale=scaler.get_scale(), GB=torch.cuda.max_memory_allocated()/1e9,
                   retries=retries, **dict(zip(keys, means)), **stats)
            if check:
                save(CACHE / (args.name + ".pth"), m.state_dict())
                if step < args.steps:
                    save(path, dict(state=m.state_dict(), opt=opt.state_dict(),
                                    scaler=scaler.state_dict(), step=step))
                else:
                    path.unlink(missing_ok=True)
            losses.clear()
            retries = 0
            clock = time.monotonic()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--init", choices=["mix90", "v9"], default="mix90")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rt", type=int, default=150)
    p.add_argument("--weight", type=float, default=0.08)
    p.add_argument("--anchor", type=float, default=0.012)
    p.add_argument("--freeze-bn", action="store_true")
    training(p.parse_args())
