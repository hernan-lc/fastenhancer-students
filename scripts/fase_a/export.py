"""Streaming export, parity and single-thread end-to-end CPU timing."""
import json
import os
import sys
import time

import numpy as np
import onnx
import torch

from scripts.export_onnx import Model, optimize
from scripts.fase_a.data import dev, OUT, rms, FS
from scripts.fase_a.evaluate import SEED, KINDS
from scripts.fase_a.fir import Filter, StreamingFilter
from scripts.stream_reference import aligned
from scripts.streaming import Stream
from scripts.v3.common import hp, model


def export(name):
    net = Model(hp("medium")).eval()
    weights = torch.load(OUT/(name+".pth"), weights_only=True, map_location="cpu")
    if "predictor.weight" in weights:
        net.model = StreamingFilter(**hp("medium").model_kwargs, cascade=any(k.startswith("denoiser.") for k in weights)).eval()
    net.model.load_state_dict(weights)
    net.model.remove_weight_reparameterizations()
    cache = net.initialize_cache(torch.zeros(1))
    path = OUT/(name+".onnx")
    torch.onnx.export(net, (torch.zeros(1, 320), *cache), str(path), dynamo=True,
                      external_data=False,
                      input_names=["wav_in"]+[f"cache_in_{i}" for i in range(len(cache))],
                      output_names=["wav_out"]+[f"cache_out_{i}" for i in range(len(cache))])
    graph = optimize(onnx.load(path), "onnxsim")
    # As in v9, evaluate the forward DFT in double precision.
    nodes = graph.graph.node
    i, dft = next((i, n) for i, n in enumerate(nodes) if n.op_type == "DFT")
    before = onnx.helper.make_node("Cast", [dft.input[0]], ["fft64"], to=onnx.TensorProto.DOUBLE)
    after = onnx.helper.make_node("Cast", ["spec64"], [dft.output[0]], to=onnx.TensorProto.FLOAT)
    dft.input[0], dft.output[0] = "fft64", "spec64"
    nodes.insert(i, before)
    nodes.insert(i+2, after)
    graph.producer_name = "fase-a"
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


@torch.no_grad()
def check(name):
    path = OUT/(name+".pth")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if "predictor.weight" in weights:
        m = Filter(**hp("medium").model_kwargs, cascade=any(k.startswith("denoiser.") for k in weights)).eval()
        m.load_state_dict(weights)
        m.stft.pad_mode = "constant"
    else:
        m = model("medium", path).eval()
    run = Stream(OUT/(name+".onnx"))
    h, d = run.hop, run.delay
    assert (h, d) == (320, 704)
    x = np.random.default_rng(67130422).normal(0, .05, 32*h+13).astype(np.float32)
    y = run(x)
    assert np.any(y) and y.shape == x.shape and not np.any(run(x*0))
    np.testing.assert_array_equal(y, run(x))
    for i in (6, 11, 21):
        np.testing.assert_array_equal(run(x[:i*h])[:i*h-d], y[:i*h-d])
    parity = []
    for meta, xs in dev(SEED, 6):
        for k in KINDS:
            x = xs[k]
            ref = aligned(m, torch.from_numpy(x[None])).numpy()[0]
            err = run(x)-ref
            parity.append(dict(i=meta["i"], kind=k, rms=rms(err), peak=float(abs(err).max())))
    data = dict(params=sum(p.numel() for p in m.parameters()), hop=h, delay=d,
                state_bytes=sum(c.nbytes for c in run.blank), parity=parity, reset=True,
                silence=True, prefix_hops=[6, 11, 21], max_abs=max(p["peak"] for p in parity),
                max_rms=max(p["rms"] for p in parity))
    (OUT/(name+".parity.json")).write_text(json.dumps(data, indent=2))
    print(name, data["max_abs"], data["max_rms"], flush=True)


def timing(names):
    assert len(os.sched_getaffinity(0)) == torch.get_num_threads() == 1
    runs = {name:Stream(OUT/(name+".onnx")) for name in names}
    results = {name:[] for name in names}
    for i, (_, xs) in enumerate(dev(SEED, 33)):
        for name in (names if i%2 else names[::-1]):
            x = xs["mix"]
            t = time.perf_counter()
            runs[name](x)
            elapsed = time.perf_counter()-t
            if i:
                results[name].append(elapsed*FS/len(x))
    report = {name:dict(rtf=r, median=float(np.median(r)), p95=float(np.percentile(r, 95)))
              for name, r in results.items()}
    (OUT/"timing.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "timing":
        timing(sys.argv[2:])
    else:
        for name in sys.argv[1:]:
            export(name)
            check(name)
