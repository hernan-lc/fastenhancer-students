"""Direct Medium adaptation with matched batches and an atomic restart."""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scripts.v3.common import model
from scripts.stream_reference import aligned
from scripts.v4.pairs import records, check, old, digest, v

root = Path(os.environ.get("V", Path.home() / "artifacts/student-v7"))
seed = 7103
batch = 8
work = root / "work"


def schedule(step):
    phase = max(0, step - 40) / 600
    return 4e-6 * min(step / 40, 1) * (.55 + .45 * math.cos(math.pi * phase))


def prepare():
    pool = [row for row in records() if row[0]["index"] < 7680 and row[0]["case"] != "silence"]
    rng = np.random.default_rng(seed)
    with (root / "train.jsonl").open("w") as f:
        for i in rng.permutation(len(pool))[:640 * batch]:
            r, _, _ = pool[i]
            z = old / "target_orig" / r["file"]
            print(json.dumps(dict(r, original=digest(z), start=int(rng.integers(47745)))), file=f)


def pair(r, mixed):
    name = r["file"]
    assert name == f'distill_{r["index"]:06}.wav' and 0 <= r["index"] < 7680
    p, q, z = [old / folder / name for folder in ("train_noisy", "train_clean", "target_orig")]
    case = check((r, p, q))
    assert digest(z) == r["original"]

    def crop(path):
        a, sr = sf.read(path, start=r["start"], frames=48000, dtype="float32")
        assert sr == 48000 and a.shape == (48000,)
        return a

    x = crop(p)
    if case == "clean_only":
        return x, x
    if case == "noise_only":
        return x, np.zeros_like(x)
    assert case == "speech_noise"
    y = crop(q)
    return x, .8 * crop(z) + .2 * y if mixed else y


def prepare_edges():
    rng = np.random.default_rng(seed + 1)
    pool = list(records())[7680:]
    groups = {}
    for case in ("noise_only", "pause_mix"):
        examples = [r for r, _, _ in pool if r["case"] == case]
        rng.shuffle(examples)
        groups[case] = iter(examples)
    rows = map(json.loads, (root / "train.jsonl").read_text().splitlines())
    speech = (r for r in rows if r["case"] == "speech_noise" and not r["reverb"])
    with (root / "edge-train.jsonl").open("w") as f:
        for _ in range(192):
            for _ in range(4):
                print(json.dumps(next(speech)), file=f)
            for case in groups:
                for _ in range(2):
                    r = next(groups[case])
                    center = sum(r["pause"]) // 2 if case == "pause_mix" else 48000
                    start = max(0, min(center - 24000, 47744))
                    print(json.dumps(dict(r, start=start)), file=f)


def edge_pair(r):
    if r["case"] == "speech_noise":
        x, y = pair(r, True)
        return x, y, np.ones_like(x)
    assert 8192 <= r["index"] < 16384 and r["file"] == f'distill_{r["index"]:06}.wav'
    p, q = [v / "work" / folder / r["file"] for folder in ("noisy", "teacher")]
    check((r, p, q))
    x, sr = sf.read(p, start=r["start"], frames=48000, dtype="float32")
    assert sr == 48000 and x.shape == (48000,)
    mask = np.ones_like(x)
    if r["case"] == "pause_mix":
        a, b = r["pause"]
        mask.fill(0)
        mask[max(0, a-r["start"]):b-r["start"]] = 1
        assert mask.any()
    else:
        assert r["case"] == "noise_only"
    return x, np.zeros_like(x), mask


def tensors(block, recipe):
    if recipe == "edge":
        samples = [edge_pair(r) for r in block]
    else:
        samples = [pair(r, recipe == "mix") for r in block]
    return [torch.from_numpy(np.stack(a)).cuda() for a in zip(*samples)]


def train(recipe):
    assert recipe in ("mix", "teacher", "edge")
    torch.manual_seed(seed)
    edge = recipe == "edge"
    data = root / ("edge-train.jsonl" if edge else "train.jsonl")
    rows = list(map(json.loads, data.open()))
    assert len(rows) == batch * (192 if edge else 640)
    initial = work / "medium-mix-192.pth" if edge else root / "medium.pth"
    signature = (recipe, digest(data), digest(initial))
    m = model("medium", initial).eval().cuda()
    for mod in m.modules():
        if isinstance(mod, torch.nn.RNNBase):
            mod.train()
    opt = torch.optim.AdamW(m.parameters(), betas=(.9, .99))
    resume = work / (recipe + ".resume")
    start = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert signature == saved["signature"]
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.cuda.set_rng_state(saved["rng"])
        start = saved["step"]
    stop = 640 if recipe == "mix" else 192
    for i in range(start, stop):
        t = time.monotonic()
        step = i + 1
        block = rows[i * batch:step * batch]
        x, y, *weights = tensors(block, recipe)
        opt.param_groups[0]["lr"] = schedule(step) * (.5 if edge else 1)
        opt.zero_grad(set_to_none=True)
        z = aligned(m, x)
        squared = (z - y).square()
        mse = (squared * weights[0]).sum(1) / weights[0].sum(1) if edge else squared.mean(1)
        error = mse / (x.square().mean(1) + 1e-5)
        loss = (error + .025).log().mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(recipe=recipe, step=step, lr=opt.param_groups[0]["lr"], loss=loss.item(),
                              nmse=error.mean().item(), norm=norm.item(), seconds=time.monotonic()-t,
                              bytes=torch.cuda.max_memory_allocated()), allow_nan=False), flush=True)
        if step % 64 == 0:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            tmp = resume.with_suffix(".tmp")
            torch.save(m.state_dict(), tmp)
            tmp.replace(work / f"medium-{recipe}-{step}.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=signature,
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "prepare":
            prepare()
        elif arg == "prepare_edges":
            prepare_edges()
        else:
            train(arg)
