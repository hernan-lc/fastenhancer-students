"""Matched waveform and multiresolution continuation of the dev incumbent."""
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scripts.v3.common import model
from scripts.stream_reference import aligned
from scripts.v4.pairs import check, digest, old, v

root = Path(os.environ.get("V", Path.home() / "artifacts/student-v8"))
work = root / "work"
batch = 8
seed = 8103
length = 24000


def example(r):
    idx, name, start = r["index"], r["file"], r["start"]
    assert name == f"distill_{idx:06}.wav"
    legacy = 0 <= idx < 7680
    assert legacy or 8192 <= idx < 16384
    p, q = ((old / "train_noisy", old / "train_clean") if legacy else
            (v / "work/noisy", v / "work/teacher"))
    case = check((r, p / name, q / name))

    def read(path):
        a, sr = sf.read(path, start=start, frames=length, dtype="float32")
        assert sr == 48000 and len(a) == length
        return a

    x = read(p / name)
    clean = case == "clean_only"
    mute = case in ("noise_only", "silence")
    pause = np.zeros_like(x)
    if case == "pause_mix":
        a, b = r["pause"]
        pause[max(0, a-start):b-start] = 1
        assert pause.any()
    if clean or mute:
        room = dry = teacher = x if clean else np.zeros_like(x)
    else:
        teacher = read(q / name)
        target = (old / "target_orig" if legacy else root / "targets") / name
        assert digest(target) == r["original"]
        if legacy:
            room = dry = read(target)
        else:
            room, dry = read(target).T
    return x, room, teacher, dry, pause, np.float32(clean), np.float32(mute)


def objective(z, x, room, teacher, dry, pause, clean, mute, spectral):
    power = x.square().mean(1) + 1e-5

    def relative(y):
        return (z-y).square().mean(1) / power

    err = relative(room)
    loss = .68 * torch.log1p(err/.025) + .32 * torch.log1p(relative(teacher)/.025)
    ratio = ((z.square().mean(1)+1e-5) / power).sqrt()
    loss = loss * (1 + .5*mute) + clean * 3 * (.9-ratio).relu().square()
    residual = (z.square()*pause).sum(1) / pause.sum(1).clamp_min(1)
    loss += 1.5 * torch.log1p(residual / (.005*power + 1e-6))
    if spectral:
        for n in (512, 2048):
            window = torch.hann_window(n, device=x.device)
            spec = torch.stft(torch.cat([z, dry]), n, n//4, window=window, return_complex=True)
            a, b = (spec.abs()+1e-5).sqrt().flatten(1).chunk(2)
            # Match shape, independent of RIR gain, polarity and fine phase.
            loss += .6 * (1-clean-mute) * (1-torch.cosine_similarity(a, b, eps=1e-6))
    return loss.mean(), err


def schedule(step):
    phase = max(0, step-64) / 1920
    return 8e-7 * min(step/64, 1) * (.55 + .45*math.cos(math.pi*phase))


def guard_batches(rows):
    # Replay disjoint examples within this continuation, changing crop context.
    rng = np.random.default_rng(seed+1)
    groups = {}
    for case in ("speech_noise", "clean_only", "noise_only", "pause_mix"):
        pool = [r for r in rows if r["case"] == case and
                (case != "speech_noise" or not r["reverb"])]
        rng.shuffle(pool)
        groups[case] = iter(pool)
    for _ in range(448):
        for case, count in zip(groups, (3, 1, 2, 2), strict=True):
            for _ in range(count):
                r = next(groups[case])
                start = int(rng.integers(71745))
                if case == "pause_mix":
                    start = max(0, min(r["pause"][0] - 6000, 71744))
                yield dict(r, start=start)


def guard_loss(z, x, room, teacher, dry, pause, clean, mute):
    power = x.square().mean(1) + 1e-5
    err = (z-room).square().mean(1) / power
    imitation = (z-teacher).square().mean(1) / power
    speech = .55 * torch.log1p(err/.025) + .45 * torch.log1p(imitation/.025)
    mask = pause + mute[:, None]
    energy = (z.square()*mask).sum(1) / mask.sum(1).clamp_min(1)
    # Keep a linear RMS term for loud failures that log loss discounts.
    quiet = torch.log1p(energy/(.005*power + 1e-6)) + 50*((energy+1e-8).sqrt()-1e-4)
    ratio = ((z.square().mean(1)+1e-5)/power).sqrt()
    identity = clean * 2 * (.9-ratio).relu().square()
    return ((1-mute)*speech + identity + quiet).mean(), err


def train(recipe):
    assert recipe in ("wave", "spec", "guard")
    torch.manual_seed(seed)
    data = root / "train.jsonl"
    rows = list(map(json.loads, data.open()))
    assert len(rows) == 1984 * batch
    initial = root / "medium-blend-9-pad.pth"
    if recipe == "guard":
        initial = work / "medium-spec-128.pth"
        rows = list(guard_batches(rows))
        data = root / "guard.jsonl"
        content = "".join(json.dumps(r) + "\n" for r in rows)
        if data.exists():
            assert data.read_text() == content
        else:
            data.write_text(content)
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
    stop = {"spec": 1984, "wave": 384, "guard": 448}[recipe]
    for i in range(start, stop):
        t = time.monotonic()
        step = i + 1
        block = rows[i * batch:step * batch]
        tensors = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*map(example, block))]
        x = tensors[0]
        opt.param_groups[0]["lr"] = schedule(step)
        if recipe == "guard":
            opt.param_groups[0]["lr"] = .9 * schedule(1 + (step-1)*1983/447)
        opt.zero_grad(set_to_none=True)
        z = aligned(m, x)
        if recipe == "guard":
            loss, error = guard_loss(z, *tensors)
        else:
            loss, error = objective(z, *tensors, spectral=recipe == "spec")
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
    for recipe in sys.argv[1:]:
        train(recipe)
