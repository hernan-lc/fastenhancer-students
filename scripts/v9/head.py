"""Fit the complex mask projection to training examples with peak headroom."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from scripts.v9.train import aligned, batch, digest, example, model, root, work


def train():
    torch.manual_seed(9105)
    initial = work / "medium-peaks-192.pth"
    data = root / "train.jsonl"
    rows = list(map(json.loads, data.open()))
    np.random.default_rng(9105).shuffle(rows)
    signature = tuple(map(digest, [initial, data, Path(__file__), Path(__file__).with_name("train.py")]))
    m = model("medium", initial).eval().cuda().requires_grad_(False)
    head = m.dec_post[3].requires_grad_()
    original = {k: v.detach().clone() for k, v in head.state_dict().items()}
    opt = torch.optim.AdamW(head.parameters(), lr=4e-5, betas=(.9, .99))
    resume = work / "head.resume"
    start = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["signature"] == signature
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.cuda.set_rng_state(saved["rng"])
        start = saved["step"]
    for step in range(start+1, 129):
        t = time.monotonic()
        block = rows[(step-1)*batch:step*batch]
        x = torch.from_numpy(np.stack([example(r)[0] for r in block])).cuda()
        opt.zero_grad(set_to_none=True)
        y = aligned(m, x)
        with torch.no_grad():
            ref = torch.func.functional_call
            params = {"dec_post.3."+k: v for k, v in original.items()}
            n, h = m.stft.n_fft, m.stft.hop_size
            offset = n//2-h
            padded = torch.nn.functional.pad(x, (offset, n//2))
            z = ref(m, params, padded)[0][:, offset:offset+x.size(1)]
            peak = z.abs().amax(1)
            target = z * (.89/peak.clamp_min(.89))[:, None]
        err = (y-target).square().mean(1)/(z.square().mean(1)+1e-6)
        loss = err.mean() + .1*(y.abs().amax(1)-.92).relu().square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(recipe="head", step=step, lr=4e-5, loss=loss.item(), nmse=err.mean().item(),
                              norm=norm.item(), seconds=time.monotonic()-t,
                              bytes=torch.cuda.max_memory_allocated()), allow_nan=False), flush=True)
        if step % 32 == 0:
            tmp = resume.with_suffix(".tmp")
            torch.save(m.state_dict(), tmp)
            tmp.replace(work / f"medium-head-{step}.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=signature,
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    train()
