"""Time all sizes in one pinned process after the validation workers exit."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from common import write, sha
from measure import root, metrics, dataset, signals, Stream

assert os.sched_getaffinity(0) == {7}
audio = [(r["file"], signals(r)[0]) for r in dataset() if r["group"] == "p232"][:10]
prev = Path(os.environ["PREV"])
files = json.loads((prev/"MANIFEST.json").read_text())["files"]
results = {}
for name in ["small-direct-992", "medium-direct-992", "large", "large-direct-992", *sys.argv[1:]]:
    path = (prev if name in ("small-direct-992", "medium-direct-992") else root)/(name+".onnx")
    if path.parent == prev:
        assert sha(path) == files[path.name]["sha256"]
    run = Stream(path)
    times = {}
    for i, (file, x) in enumerate(audio):
        t = time.perf_counter()
        run(x)
        seconds = time.perf_counter()-t
        if i:
            times[file] = seconds*48000/len(x)
    values = list(times.values())
    results[name] = dict(cpu=7, sha256=sha(path), rtfs=times, median=np.median(values),
                         p95=np.percentile(values, 95))
write(metrics/"timing.json", results)
