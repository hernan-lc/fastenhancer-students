"""Separate frame-by-frame PyTorch error from the batched waveform comparison."""
import json
import sys

import numpy as np
import torch
from common import hp, model, write
from export_onnx import Model
from measure import root, metrics, Stream, dataset, signals
from stream_reference import aligned


def error(a, b):
    diff = a - b
    return dict(max_abs=float(abs(diff).max()), rms=float(np.mean(diff**2)**0.5))


@torch.no_grad()
def diagnose(name):
    cpu = json.loads((metrics / (name + ".cpu.json")).read_text())
    file = max(cpu["parity"], key=lambda f: cpu["parity"][f]["rms"])
    row = next(r for r in dataset() if r["file"] == file)
    x = signals(row)[0]
    size = name.split("-")[0]
    run = Stream(root / (name + ".onnx"))
    m = model(size, root / (name + ".pth")).eval()
    net = Model(hp(size)).eval()
    net.model.load_state_dict(m.state_dict())
    net.model.remove_weight_reparameterizations()
    cache = net.initialize_cache(torch.zeros(1))
    chunks = []
    h, d = run.hop, run.delay
    for frame in np.pad(x, (0, d + (-(len(x)+d) % h))).reshape(-1, 1, h):
        y, *cache = net(torch.from_numpy(frame), *cache)
        chunks.append(y)
    stream = torch.cat(chunks, 1).numpy()[0, d:d+len(x)]
    waveform = aligned(m, torch.from_numpy(x[None])).numpy()[0]
    export = run(x)
    values = dict(file=file, ort_vs_full=error(export, waveform),
                  ort_vs_hops=error(export, stream), hops_vs_full=error(stream, waveform))
    print(name, values, flush=True)
    write(metrics / (name + ".diagnosis.json"), values)


for name in sys.argv[1:]:
    diagnose(name)
