"""Train only on verified train pairs. Resume at each saved milestone."""
import json
import sys
import time

import numpy as np
import soundfile as sf
import torch
from common import model
from measure import root
from stream_reference import aligned
from v4.pairs import records, check

seed = 6081
batch = 16
steps = (16, 48, 128)
work = root / "work"


def train(size):
    torch.manual_seed(seed)
    pool = list(records())
    order = np.random.default_rng(seed).permutation(len(pool))[:batch * max(steps)]
    selected = [pool[i] for i in order]
    (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r, _, _ in selected))
    m = model(size, root / (size + ".pth")).eval().cuda()
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    opt = torch.optim.AdamW(m.parameters(), lr=4e-5, betas=(0.9, 0.99))
    resume = work / (size + ".resume")
    start = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.cuda.set_rng_state(saved["rng"])
        start = saved["step"]
    t = time.monotonic()
    stop = 48 if size == "large" else max(steps)
    for i in range(start, stop):
        xs, ys = [], []
        for row in selected[i * batch:(i + 1) * batch]:
            r, p, q = row
            check(row)
            x, sx = sf.read(p, frames=48000, dtype="float32")
            y, sy = sf.read(q, frames=48000, dtype="float32")
            assert sx == sy == 48000 and x.shape == y.shape == (48000,)
            if r["case"] == "clean_only":
                y = x
            elif r["case"] in ("noise_only", "silence"):
                y.fill(0)
            elif r["case"] == "pause_mix":
                a, b = r["pause"]
                y[a:b] = 0
            xs.append(x)
            ys.append(y)
        x, y = [torch.from_numpy(np.stack(v)).cuda() for v in (xs, ys)]
        opt.zero_grad(set_to_none=True)
        loss = 0.
        micro = 4 if size == "large" else batch
        for inp, target in zip(x.split(micro), y.split(micro)):
            z = aligned(m, inp)
            per_clip = (z - target).square().mean(1) / (inp.square().mean(1) + 1e-5)
            term = per_clip.sum() / batch
            term.backward()
            loss = loss + term.detach()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(size, i + 1, loss.item(), norm.item(), time.monotonic() - t,
              torch.cuda.max_memory_allocated(), flush=True)
        if i + 1 in steps:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            torch.save(m.state_dict(), work / f"{size}-{i+1}.pth")
            tmp = resume.with_suffix(".tmp")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(),
                            rng=torch.cuda.get_rng_state(), step=i+1), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        train(name)
