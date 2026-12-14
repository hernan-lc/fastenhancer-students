import hashlib
import json
from pathlib import Path

import soundfile as sf
import torch

from utils import get_hparams
from wrappers.ns import get_model

home = Path.home()
a = home / "artifacts/student-v3"
w = a / "work"
d = home / "datasets/v2"
old = d / "distill_mixtures_train"
dev = d / "processed/eval/voicebank-demand-dev-p232-48k"
paths = {
    "p232": [dev / "noisy_testset_wav", dev / "clean_testset_wav"],
    "teacher": [old / "valid_teacher_noisy", old / "valid_teacher_clean"],
}
for group in ("mt", "edges"):
    paths[group] = [
        d / f"generated_{group}/valid" / k
        for k in ("noisy", "clean", "clean_early", "clean_dry")
    ]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def config(size):
    return f"configs/fastenhancer_48khz/{size[0]}.yaml"


def hp(size):
    return get_hparams(config(size), save=False, params=[])


def init(size, tag):
    if tag == "v2":
        return home / f"artifacts/student-v2/fastenhancer-{size}-vi-distill.pth"
    return (
        (w if size == "small" else home / "artifacts/fastenhancer/ckpt")
        / size
        / "00500.pth"
    )


def state(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    return ck.get("model", ck)


def model(size, p):
    m = get_model(hp(size))
    m.load_state_dict(state(p))
    m.stft.pad_mode = "constant"
    return m


def read(p, hop=512):
    x, s = sf.read(p, dtype="float32")
    assert s == 48000 and x.ndim == 1
    return x if hop is None else x[: len(x) // hop * hop]


def write(p, data):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(data, indent=2, allow_nan=False))
    t.replace(p)
