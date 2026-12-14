"""Keep the original update boundaries when splitting a batch on T4."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from scripts.stream_reference import aligned
from scripts.v3.common import model, sha, init
from scripts.v10.train import work, batch, seed, objective
from scripts.v11 import train as direct


def train(micro):
    assert micro in (4, 8, 16)
    torch.manual_seed(seed)
    prev = direct.root = Path(os.environ["PREV"])
    data = prev/"train.jsonl"
    assert sha(data) == "3a31de0f8314d5ffaa9a2cff6133bcd52df20bd90815cb5e1f46099949d0a07c"
    rows = list(map(json.loads, data.open()))
    assert len(rows) == 992*batch
    manifests = [prev/"alignment.jsonl", prev/"legacy.jsonl"]
    hashes = {r["file"]: r["sha256"] for p in manifests for r in map(json.loads, p.open())}
    assert hashes.keys() == {r["file"] for r in rows if direct.available(r) or
                             (r["index"] < 7680 and r["reverb"] and r["case"] == "speech_noise")}
    initial = init("large", "pub")
    assert sha(initial) == "e0f5d61219a7ace130015f137a2403436e51a4137561a2e44f73f5637df2de51"
    signature = [micro] + list(map(sha, [initial, data, *manifests, Path(__file__), Path(direct.__file__)]))
    m = model("large", initial).eval().cuda()
    assert (m.stft.hop_size, m.stft.n_fft) == (200, 1024)
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    opt = torch.optim.AdamW(m.parameters(), betas=(.9, .99))
    resume = work/"large-direct.resume"
    start = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["signature"] == signature
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.cuda.set_rng_state(saved["rng"])
        start = saved["step"]
    for step in range(start+1, 993):
        t = time.monotonic()
        opt.param_groups[0]["lr"] = 2e-7 * min(step/32, 1)
        opt.zero_grad(set_to_none=True)
        totals = torch.zeros(2, device="cuda")
        for i in range((step-1)*batch, step*batch, micro):
            block = rows[i:i+micro]
            items = [direct.corrected(r, hashes) for r in block]
            tensors = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*items)]
            x = tensors[0]
            z = aligned(m, x)
            mask = x.new_tensor(list(map(direct.available, block)))
            loss, error = objective(z, *tensors, .85, mask)
            (loss * (micro/batch)).backward()
            totals += torch.stack([loss.detach(), error.detach().mean()]) * (micro/batch)
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        print(json.dumps(dict(step=step, micro=micro, loss=totals[0].item(), nmse=totals[1].item(),
                              norm=norm.item(), seconds=time.monotonic()-t,
                              bytes=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()),
                         allow_nan=False), flush=True)
        if step % 32 == 0:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            tmp = resume.with_suffix(".tmp")
            if step == 992:
                torch.save(m.state_dict(), tmp)
                tmp.replace(work/"large-direct-992.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=signature,
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    train(int(sys.argv[1]))
