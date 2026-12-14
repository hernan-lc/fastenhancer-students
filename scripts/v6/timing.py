"""Dedicated single-core timing, independent of validation workers."""
import os
import sys
import time

import numpy as np
from common import write
from measure import root, metrics, dataset, signals, Stream

assert len(os.sched_getaffinity(0)) == 1
rows = [r for r in dataset() if r["group"] == "p232"][:10]
audio = [signals(r)[0] for r in rows]
for name in sys.argv[1:]:
    run = Stream(root / (name + ".onnx"))
    rtfs = {}
    for i, (x, row) in enumerate(zip(audio, rows)):
        start = time.perf_counter()
        run(x)
        elapsed = time.perf_counter() - start
        if i:
            rtfs[row["file"]] = elapsed * 48000 / len(x)
    values = list(rtfs.values())
    result = dict(cpu=next(iter(os.sched_getaffinity(0))), rtfs=rtfs,
                  median=float(np.median(values)), p95=float(np.percentile(values, 95)))
    print(name, result, flush=True)
    write(metrics / (name + ".timing.json"), result)
