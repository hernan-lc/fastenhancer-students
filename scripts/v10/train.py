"""One-second direct continuation on the verified v8 training pairs."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scripts.v3.common import model
from scripts.stream_reference import aligned
from scripts.v4.pairs import digest
from scripts.v9.train import example

root = Path(os.environ.get("V", Path.home() / "artifacts/student-v10"))
work = root / "work"
base = Path(os.environ["B"])
batch = 16
seed = 10103
length = 48000


def objective(z, x, room, teacher, dry, pause, clean, mute, alpha, direct):
    power = x.square().mean(1) + 1e-5
    err = (z-room).square().mean(1) / power
    imitation = (z-teacher).square().mean(1) / power
    fit = (1-alpha) * torch.log1p(err/.025) + alpha * torch.log1p(imitation/.025)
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
    loss = (1-mute)*fit + 2.8*quiet + 12*clean*deficit
    for n in (512, 2048):
        window = torch.hann_window(n, device=x.device)
        spec = torch.stft(torch.cat([z, dry]), n, n//4, window=window, return_complex=True)
        a, b = (spec.abs()+1e-5).sqrt().flatten(1).chunk(2)
        loss += 2.4 * (1-clean-mute) * (1-torch.cosine_similarity(a, b, eps=1e-6))
    # Match teacher decay per 10 ms, only penalize excess energy.
    excess = ((frames(z).square().mean(-1)+1e-8).sqrt() -
              (frames(teacher).square().mean(-1)+1e-8).sqrt()).relu()
    region = frames(pause).mean(-1)
    decay = (region * torch.log1p(excess.square()/(.0005*power[:, None]+1e-7))).sum(1)
    loss += 1.5*decay/region.sum(1).clamp_min(1)
    loss += 120*(z.abs().amax(1)-.87).relu().square()
    if direct is not None:
        loss += .5*direct*torch.log1p((z-dry).square().mean(1)/(.025*power))
    return loss.mean(), err


def room_example(row):
    """Replace legacy reverberant mixtures with their isolated room tracks."""
    item = example(row)
    if row["index"] < 7680 and row["case"] == "speech_noise" and row["reverb"]:
        _, room, _, _, pause, _, mute = item
        return room, room, room, room, pause, np.float32(1), mute
    return item


def dry_ratio(z, dry):
    """Regularized negative SI-SDR in natural units, invariant to polarity."""
    z = z - z.mean(1, keepdim=True)
    dry = dry - dry.mean(1, keepdim=True)
    cov = (z*dry).mean(1)
    corr2 = cov.square()/((z.square().mean(1)+1e-8)*(dry.square().mean(1)+1e-8))
    return torch.log((1.01-corr2)/(.01+corr2))


def train(recipe, stop):
    alpha = {"t50": .50, "t70": .70, "t85": .85, "dry85": .85, "room95": .95}[recipe]
    assert 0 < stop <= 992 and stop % 32 == 0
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
    initial = Path(os.environ["NINE"]) / "medium-speech-v9.pth"
    assert digest(initial) == "a68e1f5bc27dd497960fb7b51c09ef7ad560976747a8def713435ad1b254f465"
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
    reader = room_example if recipe == "room95" else example
    for i in range(start, stop):
        t = time.monotonic()
        step = i + 1
        block = rows[i * batch:step * batch]
        tensors = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*map(reader, block))]
        x = tensors[0]

        opt.param_groups[0]["lr"] = 2e-7 * min(step/32, 1)
        opt.zero_grad(set_to_none=True)
        z = aligned(m, x)
        direct = None
        if recipe in ("dry85", "room95"):
            available = x.new_tensor([r["index"] >= 8192 and r["case"] in
                                      ("speech_noise", "pause_mix") for r in block])
            if recipe == "dry85":
                direct = available
        loss, error = objective(z, *tensors, alpha, direct)
        if recipe == "room95":
            loss += 1.5*(available*dry_ratio(z, tensors[3])).mean()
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
