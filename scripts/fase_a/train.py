"""Matched online training. Sample index fixes every draw independently of workers."""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from functional import CompressedSTFT
from optim.adamp import AdamP
from scripts.fase_a.data import Examples, FS, OUT, V9, dev, END
from scripts.fase_a.fir import Filter
from scripts.stream_reference import aligned
from scripts.v3.common import get_model, hp, model

BATCH = 16
SEED = 67130415


def criterion(m, consistency, x, target, amp):
    if isinstance(m, Filter):
        y, ri = m(x, amp=amp)
        z = torch.view_as_complex(ri)
    else:
        obs = m.stft(x)
        with torch.autocast("cuda", enabled=amp):
            mask, _ = m.model_forward(obs)
        z = torch.view_as_complex(obs) * torch.view_as_complex(mask.float())
        y = m.stft.inverse(z)
    t = m.stft(target)
    return (.30 * F.mse_loss(z.abs(), torch.linalg.vector_norm(t, dim=-1))
            + .20 * F.mse_loss(torch.view_as_real(z), t)
            + .30 * F.mse_loss(consistency(y), consistency(target))
            + .20 * F.l1_loss(y, target))


def optimizer(m, lr):
    channel, regular, exempt = [], [], []
    for name, p in m.named_parameters():
        if p.ndim < 2 or name.endswith("original0"):
            exempt.append(p)
        elif name.endswith("original1") or (p.ndim == 3 and "dec_post.3" not in name):
            channel.append(p)
        else:
            regular.append(p)
    return AdamP([dict(params=channel, projection="channelwise"),
                  dict(params=regular, projection="auto"),
                  dict(params=exempt, projection="disabled", weight_decay=0.)],
                 lr=lr, betas=(.95, .999), wd_ratio=1., weight_decay=.01)


@torch.no_grad()
def monitor(m, consistency, valid, clips):
    m.eval()
    loss = np.mean([criterion(m, consistency, x, t, False).item() for x, t in valid])
    x, clean, end = clips
    y = aligned(m, x)
    z = aligned(m, clean)

    def rms(a):
        return a.square().mean(-1).sqrt()

    def tails(a):
        return rms(torch.stack([v[p+4800:p+24000] for v, p in zip(a, end)])).mean().item()

    result = dict(valid=float(loss), tail=tails(y), tail_in=tails(x),
                  clean_err=rms(z-clean).mean().item(),
                  clean_level=(20*(rms(z)/rms(clean)).log10()).mean().item(),
                  room_level=(20*(rms(y)/rms(x)).log10()).mean().item())
    m.train()
    return result


def training(args):
    torch.manual_seed(SEED)
    lr = .002 if args.init == "scratch" else .0002
    size = FS * args.seconds
    m = get_model(hp("medium")) if args.init == "scratch" else model("medium", V9)
    if args.fir:
        head = Filter(**hp("medium").model_kwargs, replace=args.fir == "replace",
                      cascade=args.fir == "cascade")
        missing, extra = head.load_state_dict(m.state_dict(), strict=False)
        if head.denoiser is not None:
            head.denoiser.load_state_dict(m.state_dict())
            missing = [k for k in missing if not k.startswith("denoiser.")]
        assert set(missing) == {"predictor.weight", "predictor.bias"} and not extra
        m = head
    m.stft.pad_mode = "constant"
    if args.fast:
        from scripts.fase_a.layout import optimize
        optimize(m)
    m.cuda().train()
    consistency = CompressedSTFT(1024, 320, 1024, "hann", compression=.3).cuda()
    consistency.pad_mode = "constant"
    opt = optimizer(m, lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    path = OUT / (args.name+".resume")
    start = 0
    signature = {k:v for k,v in vars(args).items() if k != "stop"}
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["signature"] == signature
        m.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["step"]
    end = args.stop or args.steps
    print(signature, start, end, flush=True)
    ex = Examples("train", SEED, size, args.dry)
    loader = DataLoader(ex, batch_size=BATCH, sampler=range(start*BATCH, end*BATCH),
                        num_workers=5, pin_memory=True, prefetch_factor=2)
    valid = [(x.cuda(), t.cuda()) for x, t in DataLoader(
        Examples("valid", SEED+1, size, args.dry), batch_size=8, sampler=range(48))]
    cases = list(dev(SEED+2, 12))
    clips = [torch.tensor(np.stack([xs[k] for _, xs in cases]), device="cuda")
             for k in ("room", "clean")] + [[END+r["p"] for r, _ in cases]]

    def record(**r):
        line = json.dumps(r, allow_nan=False)
        print(line, flush=True)
        with (OUT/(args.name+".jsonl")).open("a") as f:
            print(line, file=f)

    record(step=start, **monitor(m, consistency, valid, clips))
    clock = time.monotonic()
    losses = []
    for step, (x, t) in enumerate(loader, start+1):
        x, t = x.cuda(non_blocking=True), t.cuda(non_blocking=True)
        rate = (lr*step/500 if step <= 500 else
                1e-6 + .5*(lr-1e-6)*(1+math.cos(math.pi*(step-500)/(args.steps-500))))
        for g in opt.param_groups:
            g["lr"] = rate
        for attempt in range(16):
            opt.zero_grad(set_to_none=True)
            loss = criterion(m, consistency, x, t, True)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
        else:
            raise RuntimeError("repeated nonfinite gradients")
        losses.append(loss.item())
        if step in (1, 5, 20) or step % 50 == 0 or step == end:
            duration = time.monotonic()-clock
            metrics = {}
            if step == end or step % 500 == 0:
                metrics = monitor(m, consistency, valid, clips)
                tmp = path.with_suffix(".tmp")
                if step == args.steps:
                    torch.save(m.state_dict(), tmp)
                    tmp.replace(path.with_suffix(".pth"))
                    path.unlink(missing_ok=True)
                else:
                    torch.save(dict(signature=signature, state=m.state_dict(), step=step,
                                    opt=opt.state_dict(), scaler=scaler.state_dict()), tmp)
                    tmp.replace(path)
            record(step=step, seconds=duration/len(losses), lr=rate, loss=float(np.mean(losses)),
                   scale=scaler.get_scale(), GB=torch.cuda.max_memory_allocated()/1e9, **metrics)
            losses.clear()
            clock = time.monotonic()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--init", choices=["scratch", "v9"], default="v9")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--fir", choices=["joint", "replace", "cascade"])
    p.add_argument("--fast", action="store_true")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--stop", type=int)
    p.add_argument("--seconds", type=int, default=2)
    training(p.parse_args())
