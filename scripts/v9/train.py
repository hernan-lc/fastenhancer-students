"""One-second direct continuation on the verified v8 training pairs."""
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

root = Path(os.environ.get("V", Path.home() / "artifacts/student-v9"))
work = root / "work"
base = Path(os.environ["B"])
batch = 16
seed = 9103
length = 48000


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
        target = (old / "target_orig" if legacy else base / "targets") / name
        assert digest(target) == r["original"]
        if legacy:
            room = dry = read(target)
        else:
            room, dry = read(target).T
    return x, room, teacher, dry, pause, np.float32(clean), np.float32(mute)



def objective(z, x, room, teacher, dry, pause, clean, mute):
    power = x.square().mean(1) + 1e-5
    err = (z-room).square().mean(1) / power
    imitation = (z-teacher).square().mean(1) / power
    fit = .61 * torch.log1p(err/.025) + .39 * torch.log1p(imitation/.025)
    # Reduce zero-target pressure where the isolated room signal persists.
    def frames(t):
        return t.reshape(len(t), -1, 480)

    tail = frames(room).square().mean(-1)
    floor = .001 * power[:, None] + 1e-7
    weight = frames(pause) * (floor/(floor+tail)).unsqueeze(-1)
    mask = weight.flatten(1) + mute[:, None]
    energy = (z.square()*mask).sum(1) / (pause.sum(1)+mute*x.size(1)).clamp_min(1)
    quiet = torch.log1p(energy/(.005*power+1e-6)) + 45*((energy+1e-8).sqrt()-1e-4)
    # Per-example log level deficit with bounded slope near digital silence.
    ratio = ((z.square().mean(1)+1e-8)/(x.square().mean(1)+1e-8)).sqrt()
    deficit = torch.log(.95/(ratio+.05)).relu().square()
    loss = (1-mute)*fit + 1.45*quiet + 2.5*clean*deficit
    for n in (512, 2048):
        window = torch.hann_window(n, device=x.device)
        spec = torch.stft(torch.cat([z, dry]), n, n//4, window=window, return_complex=True)
        a, b = (spec.abs()+1e-5).sqrt().flatten(1).chunk(2)
        loss += .8 * (1-clean-mute) * (1-torch.cosine_similarity(a, b, eps=1e-6))
    return loss.mean(), err


def train(recipe, stop):
    assert recipe in ("spec", "balanced") and 0 < stop <= 992 and stop % 32 == 0
    torch.manual_seed(seed)
    data = base / "train.jsonl"
    assert digest(data) == "98ae4e1780829ef0b11eb8816f56df30da3f10b0105dd9ece045dd6fc225f4a4"
    rows = list(map(json.loads, data.open()))
    assert len({r["index"] for r in rows}) == len(rows) == 992 * batch
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    for r in rows:
        r["start"] = int(rng.integers(47745))
        if r["case"] == "pause_mix":
            a, b = r["pause"]
            r["start"] = max(0, a - 12000)
            assert b <= r["start"] + length
    data = root / "train.jsonl"
    content = "".join(json.dumps(r) + "\n" for r in rows)
    if data.exists():
        assert data.read_text() == content
    else:
        data.write_text(content)
    initial = base / ("medium-spec-128.pth" if recipe == "spec" else "medium-balanced-v8.pth")
    assert digest(initial) == ("2644937b3ab58f9dc28f15334a0cd731d11bd3db6322caa9d47f7eb73dc5b7cb"
                               if recipe == "spec" else
                               "01e3dce8361fbc14a662e856466ec77ce1c1e77857acf320e6cfeeadd1569bb4")
    signature = (recipe, digest(data), digest(initial), digest(Path(__file__)))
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
    for i in range(start, stop):
        t = time.monotonic()
        step = i + 1
        block = rows[i * batch:step * batch]
        tensors = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*map(example, block))]
        x = tensors[0]

        opt.param_groups[0]["lr"] = 2e-7 * min(step/32, 1)
        opt.zero_grad(set_to_none=True)
        z = aligned(m, x)
        loss, error = objective(z, *tensors)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(recipe=recipe, step=step, lr=opt.param_groups[0]["lr"], loss=loss.item(),
                              nmse=error.mean().item(), norm=norm.item(), seconds=time.monotonic()-t,
                              bytes=torch.cuda.max_memory_allocated()), allow_nan=False), flush=True)
        if step % 32 == 0:
            assert all(torch.isfinite(v).all() for v in m.state_dict().values())
            tmp = resume.with_suffix(".tmp")
            torch.save(m.state_dict(), tmp)
            tmp.replace(work / f"medium-{recipe}-{step}.pth")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), signature=signature,
                            rng=torch.cuda.get_rng_state(), step=step), tmp)
            tmp.replace(resume)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
