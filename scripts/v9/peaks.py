"""Continue the complete pass with explicit peak pressure on training audio."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from scripts.v9.train import work, root, aligned, model, batch, example, objective, digest


def batches():
    rng = np.random.default_rng(9104)
    groups = {}
    for r in map(json.loads, (root / "train.jsonl").open()):
        groups.setdefault(r["case"], []).append(r)
    for pool in groups.values():
        rng.shuffle(pool)
    for _ in range(192):
        for case, count in (("noise_only", 4), ("pause_mix", 4), ("speech_noise", 6), ("clean_only", 2)):
            for _ in range(count):
                r = groups[case].pop()
                start = int(rng.integers(47745))
                if case == "pause_mix":
                    a, b = r["pause"]
                    start = int(rng.integers(max(0, b-48000), min(47744, a)+1))
                yield dict(r, start=start)


def train():
    torch.manual_seed(9104)
    initial = work / "medium-balanced-992.pth"
    rows = list(batches())
    assert len(rows) == len({r["index"] for r in rows}) == 192*batch
    data = root / "peaks.jsonl"
    data.write_text("".join(json.dumps(r)+"\n" for r in rows))
    signature = tuple(map(digest, [initial, data, Path(__file__), Path(__file__).with_name("train.py")]))
    m = model("medium", initial).eval().cuda()
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    opt = torch.optim.AdamW(m.parameters(), betas=(.9, .99))
    resume = work / "peaks.resume"
    start = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["signature"] == signature
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.cuda.set_rng_state(saved["rng"])
        start = saved["step"]
    for step in range(start+1, 193):
        t = time.monotonic()
        block = rows[(step-1)*batch:step*batch]
        xs = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*map(example, block))]
        lr = 3e-7 * min(step/16, 1)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        z = aligned(m, xs[0])
        loss, err = objective(z, *xs)
        peak = z.abs().amax(1)
        loss = loss + 180*(peak-.85).relu().square().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(recipe="peaks", step=step, lr=lr, loss=loss.item(),
                              nmse=err.mean().item(), norm=norm.item(), peak=peak.max().item(),
                              seconds=time.monotonic()-t, bytes=torch.cuda.max_memory_allocated()),
                         allow_nan=False), flush=True)
        if step % 32 == 0:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            tmp = resume.with_suffix(".tmp")
            torch.save(m.state_dict(), tmp)
            tmp.replace(work / f"medium-peaks-{step}.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=signature,
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    train()
