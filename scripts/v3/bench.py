import sys
import time

import numpy as np
from streaming import Stream
from stream_reference import aligned
import torch
from common import a, hp, model, paths, read, w, write
from export_onnx import Model, optimize

import onnx


def bench(name, export_only=False, producer="student-v3", full_length=False):
    size = name.split("-")[0]
    p = w / (name + ".pth")
    target = p.with_suffix(".onnx")
    m = model(size, p).eval()
    net = Model(hp(size)).eval()
    net.model.load_state_dict(m.state_dict())
    net.model.remove_weight_reparameterizations()
    train_params = sum(t.numel() for t in m.parameters())
    params = sum(t.numel() for t in net.parameters())
    cache = net.initialize_cache(torch.zeros(1))
    if not target.exists() or target.stat().st_mtime_ns < p.stat().st_mtime_ns:
        tmp = target.with_suffix(".tmp.onnx")
        torch.onnx.export(
            net,
            (torch.zeros(1, net.model.stft.hop_size), *cache),
            str(tmp),
            dynamo=True,
            external_data=False,
            input_names=["wav_in"] + [f"cache_in_{i}" for i in range(len(cache))],
            output_names=["wav_out"] + [f"cache_out_{i}" for i in range(len(cache))],
        )
        onnx.checker.check_model(str(tmp))
        tmp.replace(target)
    graph = onnx.load(str(target))
    if graph.producer_name != producer:
        graph = optimize(graph, "onnxsim")
        graph.producer_name = producer
        onnx.checker.check_model(graph)
        onnx.save(graph, str(target))
    if export_only:
        return
    run = Stream(target)
    assert (run.hop, run.delay) == (m.stft.hop_size, m.stft.n_fft - m.stft.hop_size)
    times = []
    parity = {}
    with torch.no_grad():
        dev = sorted(paths["p232"][0].glob("p232_*.wav"))
        for f in dev[:6] + dev[20::20] + sorted(paths["edges"][0].glob("*.wav")):
            x = read(f, hop=None if full_length else run.hop)
            ref = aligned(m, torch.from_numpy(x[None])).numpy()[0]
            t = time.perf_counter()
            y = run(x)
            elapsed = time.perf_counter() - t
            if f.name.startswith("p232"):
                times.append(elapsed * 48000 / len(x))
            err = y - ref
            parity[f.name] = {
                "max_abs": float(abs(err).max()),
                "rms": float(np.mean(err**2) ** 0.5),
                "peak": float(abs(y).max()),
                "over": int((abs(y) >= 1).sum()),
            }
            assert np.isfinite(y).all()
    rtf = float(np.median(times[1:]))
    res = {
        "params": train_params,
        "deployed_params": params,
        "onnx_bytes": target.stat().st_size,
        "pth_bytes": p.stat().st_size,
        "cache_bytes": sum(t.nbytes for t in run.blank),
        "rtf": rtf,
        "xrt": 1 / rtf,
        "parity": parity,
        "rtfs": times,
    }
    write(a / "metrics" / f"{name}.cpu.json", res)
    print(name, params, rtf, max(r["max_abs"] for r in parity.values()), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        bench(name)
