"""One Medium fine-tune. All supervision is training-only."""

import json
import math
import time
from collections import Counter
from itertools import islice

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from functional import CompressedSTFT
from scripts.fase_a.data import END, FS, OUT, dev, rms
from scripts.fase_a.evaluate import si
from scripts.fase_a.layout import optimize
from scripts.fase_a.train import optimizer
from scripts.iter_final.bank import SEED as BANK_SEED
from scripts.iter_final.bank import V9, pairs
from scripts.iter_final.data import BATCH, CACHE, SEED, SLOTS, STEPS, WET, Mixed
from scripts.stream_reference import aligned
from scripts.v3.common import model, write

DRY = slice(WET, 14)
CUT = slice(5, 7)
PEAK_LR = 2e-4


def pad(x):
    return F.pad(x, (192, 512))


def predict(m, x):
    obs = m.stft(pad(x))
    with torch.autocast("cuda"):
        mask, _ = m.model_forward(obs)
    z = torch.view_as_complex(obs) * torch.view_as_complex(mask.float())
    return m.stft.inverse(z)[:, 192 : 192 + FS], z


def avg(x):
    return x.flatten(1).mean(1)


def square(x):
    return avg(x.square())


def criterion(m, consistency, x, target, vi, anchor, extra=None, anchor_weight=0.012):
    y, z = predict(m, x)
    t = m.stft(pad(target))
    c = consistency(y)
    # Fase A's base loss, kept separate per example.
    base = (
        0.30 * square(z.abs() - torch.linalg.vector_norm(t, dim=-1))
        + 0.20 * square(torch.view_as_real(z) - t)
        + 0.30 * square(c - consistency(target))
        + 0.20 * avg((y - target).abs())
    )
    # Magnitudes avoid imposing VI's phase on the RTS reference.
    teacher = square(
        torch.linalg.vector_norm(c[:WET], dim=-1)
        - torch.linalg.vector_norm(consistency(vi[:WET].float()), dim=-1)
    )
    # These two examples have at least 250 ms of source silence and no noise.
    late = torch.log1p(square(y[CUT, -5760:]) / (1e-5 * square(x[CUT]) + 1e-9))
    # Normalized waveform errors retain detail at high SNR.
    p = square(x[DRY])
    clean = torch.log1p(square(y[DRY] - target[DRY]) / (0.025 * p + 1e-6))
    v9 = torch.log1p(square(y[DRY] - anchor) / (0.010 * p + 1e-6))
    terms = {
        "rts": 0.85 * base[:WET].sum(),
        "vi": 0.15 * teacher.sum(),
        "late": 0.003 * late.sum(),
        "dry": base[DRY].sum(),
        "detail": 0.010 * clean.sum(),
        "anchor": anchor_weight * v9.sum(),
        "clean": base[14],
        "noise": base[15],
    }
    if extra is not None:
        terms.update(extra(y))
    return torch.stack(list(terms.values())) / BATCH, list(terms)


def validation():
    # Fixed partial diagnostics drawn solely from the two evaluation banks.
    cases = list(dev(BANK_SEED, 32))
    wet = [
        torch.tensor(np.stack([x[k] for r, x in cases]), device="cuda") for k in ("room", "clean")
    ]
    ends = [END + r["p"] for r, x in cases]
    dry = list(islice(pairs(), 32))
    # Right padding with zeros leaves compensated outputs unchanged for a causal model.
    width = max(len(x) for f, x, t in dry)
    batch = np.stack([np.pad(x, (0, width - len(x))) for f, x, t in dry])
    return *wet, ends, torch.tensor(batch, device="cuda"), [t for f, x, t in dry]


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
    return {
        "tail": np.mean([rms(y[e + 4800 : e + 24000]) for y, e in zip(room, ends)]),
        "clean_err": np.mean([rms(y) for y in errors]),
        "p232": np.mean([si(y[: len(t)], t) for y, t in zip(speech, targets)]),
    }


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def training():
    assert int((CACHE / "ready").read_text()) == STEPS * WET
    torch.manual_seed(SEED)
    m = optimize(model("medium", V9)).cuda().train()
    frozen = optimize(model("medium", V9)).cuda().eval().requires_grad_(False)
    consistency = CompressedSTFT(1024, 320, 1024, "hann", compression=0.3).cuda()
    consistency.pad_mode = "constant"
    opt = optimizer(m, PEAK_LR)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    path = CACHE / "mixed.resume"
    log = OUT / "mixed.jsonl"
    start = 0
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["step"]
        log.write_text(
            "".join(
                line + "\n"
                for line in log.read_text().splitlines()
                if json.loads(line)["step"] <= start
            )
        )
    else:
        assert not log.exists()
    loader = DataLoader(
        Mixed(),
        batch_size=BATCH,
        sampler=range(start * BATCH, STEPS * BATCH),
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
    )
    valid = validation()

    def record(**data):
        line = json.dumps(data, allow_nan=False)
        with log.open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    if start == 0:
        record(step=0, **monitor(m, valid))
    clock = time.monotonic()
    losses = []
    retries = 0
    for step, batch in enumerate(loader, start + 1):
        x, t, vi = [a.cuda(non_blocking=True) for a in batch]
        rate = (
            PEAK_LR * step / 500
            if step <= 500
            else 1e-6
            + 0.5 * (PEAK_LR - 1e-6) * (1 + math.cos(math.pi * (step - 500) / (STEPS - 500)))
        )
        for g in opt.param_groups:
            g["lr"] = rate
        with torch.no_grad():
            anchor = predict(frozen, x[DRY])[0]
        # Restore running statistics on a skipped AMP update.
        bn = [(b, b.clone()) for b in m.buffers()]
        for attempt in range(16):
            opt.zero_grad(set_to_none=True)
            values, keys = criterion(m, consistency, x, t, vi, anchor)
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
        if step in (1, 5, 20) or step % 50 == 0:
            means = torch.stack(losses).mean(0).cpu().tolist()
            duration = time.monotonic() - clock
            stats = monitor(m, valid) if step % 500 == 0 else {}
            record(
                step=step,
                seconds=duration / len(losses),
                lr=rate,
                loss=sum(means),
                scale=scaler.get_scale(),
                GB=torch.cuda.max_memory_allocated() / 1e9,
                retries=retries,
                **dict(zip(keys, means)),
                **stats,
            )
            if step % 500 == 0:
                if step == STEPS:
                    save(OUT / "mixed.pth", m.state_dict())
                    write(
                        OUT / "train.json",
                        {
                            "steps": step,
                            "batch": BATCH,
                            "frames": FS,
                            "seed": SEED,
                            "counts": {k: n * step for k, n in Counter(SLOTS).items()},
                            "verified_labels": step * WET,
                            "peak_lr": PEAK_LR,
                        },
                    )
                    path.unlink(missing_ok=True)
                else:
                    save(
                        path,
                        {
                            "state": m.state_dict(),
                            "opt": opt.state_dict(),
                            "scaler": scaler.state_dict(),
                            "step": step,
                        },
                    )
            losses.clear()
            retries = 0
            clock = time.monotonic()


if __name__ == "__main__":
    training()
