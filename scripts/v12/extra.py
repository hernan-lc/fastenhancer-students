"""One additional epoch from the complete v11 Medium optimizer state."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.stream_reference import aligned
from scripts.v3.common import model, sha
from scripts.v10.train import root, work, batch, seed, objective
from scripts.v11 import train as direct


def extend():
    assert (root/"metrics/effects.json").is_file()
    torch.manual_seed(seed)
    prev = direct.root = Path(os.environ["PREV"])
    inputs = json.loads((root/"inherited.json").read_text())["external"]
    for k, meta in inputs.items():
        assert sha(prev/k) == meta["sha256"]
    rows = list(map(json.loads, (prev/"train.jsonl").open()))
    assert len(rows) == 992*batch
    hashes = {r["file"]: r["sha256"] for p in ("alignment.jsonl", "legacy.jsonl")
              for r in map(json.loads, (prev/p).open())}
    resume = work/"medium-extra.resume"
    state = torch.load(resume if resume.exists() else prev/"work/medium-direct.resume",
                       map_location="cpu", weights_only=False)
    assert 992 <= state["step"] <= 1984 and state["signature"][0] == "direct"
    m = model("medium", prev/"medium-direct-992.pth").eval().cuda()
    m.load_state_dict(state["model"])
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    opt = torch.optim.AdamW(m.parameters(), betas=(.9, .99))
    opt.load_state_dict(state["opt"])
    assert opt.param_groups[0]["lr"] == 2e-7
    torch.cuda.set_rng_state(state["rng"])
    for step in range(state["step"]+1, 1985):
        t = time.monotonic()
        i = (step-993)*batch
        block = rows[i:i+batch]
        items = [direct.corrected(r, hashes) for r in block]
        tensors = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*items)]
        x = tensors[0]
        opt.zero_grad(set_to_none=True)
        z = aligned(m, x)
        loss, error = objective(z, *tensors, .85, x.new_tensor(list(map(direct.available, block))))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        print(json.dumps(dict(step=step, loss=loss.item(), nmse=error.mean().item(),
                              norm=norm.item(), seconds=time.monotonic()-t,
                              bytes=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()),
                         allow_nan=False), flush=True)
        if step % 32 == 0:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            tmp = resume.with_suffix(".tmp")
            if step == 1984:
                torch.save(m.state_dict(), tmp)
                tmp.replace(work/"medium-direct-1984.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=state["signature"],
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    extend()
