"""One-thread parity, cache checks, memory and examples."""
import json
import subprocess
import sys

import numpy as np
import onnx
import soundfile as sf
from common import write
from measure import root, metrics, Stream, dataset, signals
from v3 import bench


def check(name):
    path = root / (name + ".onnx")
    onnx.checker.check_model(str(path))
    run = Stream(path)
    h, d = run.hop, run.delay
    x = np.random.default_rng(6081).normal(0, 0.05, 32*h+13).astype(np.float32)
    y = run(x)
    assert np.any(y) and y.shape == x.shape and not np.any(run(x * 0))
    np.testing.assert_array_equal(y, run(x))
    for i in (6, 11, 21):
        end = i*h - d
        assert end > 0
        np.testing.assert_array_equal(run(x[:i*h])[:end], y[:end])
    for r in dataset():
        if r["file"] not in {"p232_001.wav", "valid_0000_snr-05.wav",
                             "valid_0000_clean_only.wav", "valid_0002_pause_mix.wav",
                             "valid_0004_noise_only.wav"}:
            continue
        inp, ref, *_ = signals(r)
        def save(tag, audio):
            sf.write(root / "audio" / (tag + "-" + r["file"]), audio, 48000, subtype="FLOAT")
        save(name, run(inp))
        if name == "tiny":
            save("input", inp)
            save("ref", ref)
            save("vi", np.load(root / "work/vi" / (r["group"] + r["file"] + ".npy")))
    bench.a = bench.w = root
    producer = "student-v5" if name in ("tiny", "base", "small") else "student-v6"
    bench.bench(name, producer=producer, full_length=True)
    result = metrics / (name + ".cpu.json")
    s = json.loads(result.read_text())
    assert len(s["parity"]) == 65
    maximum = max(r["max_abs"] for r in s["parity"].values())
    rms = max(r["rms"] for r in s["parity"].values())
    s["strict_parity"] = maximum < 1e-3 and rms < 1e-5
    if not s["strict_parity"]:
        print(name, "parity warning", maximum, rms, flush=True)
    rss = subprocess.check_output([sys.executable, "scripts/v3/memory.py", str(path)])
    s.update(hop=h, delay=d, prefix_hops=[6, 11, 21], reset=True, silence=True,
             max_abs=maximum, max_rms=rms, ort_rss_delta_bytes=int(rss))
    write(result, s)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        check(n)
