"""Generate only the new train shard. Each block has independent seeds."""

import hashlib
import json
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from utils import get_hparams
from utils.data.ns_on_the_fly import NSOnTheFlyDataset, SNRMixer

root = Path.home() / "artifacts/student-v3/work"
src = root / "noisy"

h = get_hparams(
    "configs/fastenhancer_48khz/t_v2_finetune_early_lowlr.yaml", save=False, params=[]
).data
ds = NSOnTheFlyDataset(
    h, keys=["clean", "noise", "rir", "is_reverb", "filename"], mode="train"
)
mixer = SNRMixer(sr=48000, **h.snr_mixer, reverb=h.reverb)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def synthesize(start):
    rows = []
    for i in range(start, start + 32):
        random.seed(20251212 + i)
        np.random.seed(20251212 + i)
        row = ds[i]
        case = random.Random(i + 341).choices(
            ["speech_noise", "pause_mix", "noise_only", "clean_only", "silence"],
            [62, 12, 12, 12, 2],
        )[0]
        row["case"] = case
        if case == "pause_mix":
            a = random.randint(8000, 48000)
            b = a + random.randint(12000, 32000)
            row["clean"][a:b] = 0
            row["clean"][a - 480 : a] *= torch.linspace(1, 0, 480)
            row["clean"][b : b + 480] *= torch.linspace(0, 1, 480)
            row["pause"] = [a, b]
        if case == "clean_only":
            row["is_reverb"] = False
            row["rir"].zero_()
            row["rir"][0] = 1
        rows.append(row)
    random.seed(40200 + start)
    torch.manual_seed(40200 + start)
    mixer.clean_only_prob = 0.1
    mixer.noise_only_end = 0.2
    mixer.silence_end = 0.3
    # Supply explicit case masks through the mixer's normal gain path.
    mixer.case_draw = torch.tensor(
        [
            {"clean_only": 0.05, "noise_only": 0.15, "silence": 0.25}.get(
                r["case"], 0.9
            )
            for r in rows
        ]
    )[:, None]
    _, noise, x = mixer(
        *(torch.stack([r[k] for r in rows]) for k in ["clean", "noise", "rir"]),
        torch.tensor([r["is_reverb"] for r in rows]),
    )
    assert torch.isfinite(x).all()
    return rows, noise, x


def block(start):
    src.mkdir(exist_ok=True)
    meta = root / f"{start}.jsonl"
    if meta.exists():
        return
    rows, noise, x = synthesize(start)
    lines = []
    for j, r in enumerate(rows):
        name = f"distill_{start + j:06}.wav"
        tmp = src / ("tmp" + name)
        sf.write(tmp, x[j].numpy(), 48000, subtype="PCM_16")
        tmp.replace(src / name)
        sources = {
            k + "/" + f: sha(getattr(ds, k + "_dir") / f)
            for k in ["clean", "noise"]
            for f in r["filename"][k]
        }
        if r["is_reverb"]:
            f = r["filename"]["rir"]
            sources["rir/" + f] = sha(ds.rir_dir / f)
        case = r["case"]
        if not x[j].any():
            case = "silence"
        elif not noise[j].any():
            case = "clean_only"
        elif torch.equal(noise[j], x[j]):
            case = "noise_only"
        lines.append(
            json.dumps(
                {
                    "file": name,
                    "index": start + j,
                    "case": case,
                    "pause": r.get("pause"),
                    "sources": sources,
                    "sha256": sha(src / name),
                    "snr_draw": mixer.last_snr[j],
                    "reverb": r["is_reverb"] and case in ("pause_mix", "speech_noise"),
                }
            )
        )
    tmp = meta.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(meta)


if __name__ == "__main__":
    with mp.Pool(4) as pool:
        for i, _ in enumerate(pool.imap(block, range(8192, 16384, 32))):
            if i % 16 == 0:
                print(i, flush=True)
