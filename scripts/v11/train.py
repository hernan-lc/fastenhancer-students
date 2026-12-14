"""Dry85 continuation with direct-path crops, identical order for both sizes."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from scripts.v3.common import model, sha
from scripts.stream_reference import aligned
from scripts.v10.train import root, work, batch, seed, length, objective, example


def available(r):
    return r["index"] >= 8192 and r["case"] in ("speech_noise", "pause_mix")


def corrected(r, hashes):
    item = list(example(r))
    if r["file"] in hashes:
        path = root/"targets"/r["file"]
        assert sha(path) == hashes[r["file"]]
        dry, sr = sf.read(path, dtype="float32")
        assert sr == 48000 and dry.shape == (length,)
        item[3] = dry
    return item


def train(size, recipe):
    assert recipe in ('direct', 'dry85')
    torch.manual_seed(seed)
    data = root/"train.jsonl"
    assert sha(data) == "3a31de0f8314d5ffaa9a2cff6133bcd52df20bd90815cb5e1f46099949d0a07c"
    rows = list(map(json.loads, data.open()))
    manifests = [root/"alignment.jsonl", root/"legacy.jsonl"]
    hashes = {r["file"]: r["sha256"] for p in manifests for r in map(json.loads, p.open())}
    assert hashes.keys() == {r["file"] for r in rows if available(r) or
                             (r["index"] < 7680 and r["reverb"] and r["case"] == "speech_noise")}
    if recipe == "dry85":
        hashes = {}
    if size == "medium":
        initial = Path(os.environ["NINE"])/"medium-speech-v9.pth"
        assert sha(initial) == "a68e1f5bc27dd497960fb7b51c09ef7ad560976747a8def713435ad1b254f465"
    else:
        assert size == "small"
        initial = root.parent/"student-v5/small.pth"
        assert sha(initial) == "b848ccc4e950246551781215210273ff15f8b3a4faf169bdea3c367054d739f5"
    signature = [recipe] + list(map(sha, [initial, data, *manifests, Path(__file__), Path("scripts/v10/train.py")]))
    m = model(size, initial).eval().cuda()
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    opt = torch.optim.AdamW(m.parameters(), betas=(.9, .99))
    name = size+"-"+recipe
    resume = work/(name+".resume")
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
        block = rows[(step-1)*batch:step*batch]
        items = [corrected(r, hashes) for r in block]
        tensors = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*items)]
        x = tensors[0]
        opt.param_groups[0]["lr"] = 2e-7 * min(step/32, 1)
        opt.zero_grad(set_to_none=True)
        z = aligned(m, x)
        loss, error = objective(z, *tensors, .85, x.new_tensor(list(map(available, block))))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(step=step, loss=loss.item(), nmse=error.mean().item(), norm=norm.item(),
                              seconds=time.monotonic()-t, bytes=torch.cuda.max_memory_allocated()),
                         allow_nan=False), flush=True)
        if step % 32 == 0:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            tmp = resume.with_suffix(".tmp")
            if step == 992:
                torch.save(m.state_dict(), tmp)
                tmp.replace(work/f"{name}-{step}.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=signature,
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    train(*sys.argv[1:])
