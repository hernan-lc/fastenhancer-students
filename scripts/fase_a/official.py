"""A1. Compare at 16 kHz. v9 runs at its native rate before downsampling."""
import io
import json
import zipfile

import numpy as np
import torch
import yaml
from scipy.signal import resample_poly

from models.fastenhancer.default.model import Model
from scripts.fase_a.data import dev, OUT, V9, END, rms
from scripts.stream_reference import aligned
from scripts.v3.common import model


def tiny():
    with zipfile.ZipFile(OUT/"t_rts0.15.zip") as z:
        prefix = "logs/dns_16khz/t_rts0.15/"
        m = Model(**yaml.safe_load(z.read(prefix+"config.yaml"))["model_kwargs"])
        ck = torch.load(io.BytesIO(z.read(prefix+"00200.pth")), map_location="cpu", weights_only=True)
        m.load_state_dict(ck["model"])
    m.stft.pad_mode = "constant"
    return m.eval()


@torch.inference_mode()
def main():
    t = tiny().cuda()
    base = model("medium", V9).eval().cuda()
    results = []
    for meta, xs in dev(67130413, 18):
        x = np.stack([xs["room"], xs["mix"]])
        y = aligned(base, torch.from_numpy(x).cuda()).cpu().numpy()
        x16, y16 = resample_poly(np.stack([x, y]), 1, 3, axis=-1)
        z = aligned(t, torch.from_numpy(x16).cuda()).cpu().numpy()
        end = round((END+meta["p"])/3)
        for j, kind in enumerate(["room", "mix"]):
            row = dict(**meta, kind=kind)
            for name, a in zip(["input", "v9", "tiny"], [x16, y16, z]):
                row[name] = rms(a[j, end+1600:end+8000])
                row[name+"_voice"] = rms(a[j, :end])
            results.append(row)
    (OUT/"a1.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for kind in ["room", "mix"]:
        for key in ["input", "v9", "tiny"]:
            a = np.array([[r[key], r[key+"_voice"]] for r in results if r["kind"] == kind])
            print(kind, key, a.mean(0), np.sqrt((a**2).mean(0)))


if __name__ == "__main__":
    main()
