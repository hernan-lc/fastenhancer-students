"""Pure-python onnxruntime probe with the same interface as probe.py."""
from contextlib import contextmanager
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/home/ubuntu/artifacts/iter2/scripts')


@contextmanager
def probe(name):
    from streaming import Stream
    graph = str(ROOT / 'web/public/models' / f'{name}.onnx')
    import onnxruntime as ort

    def run(samples):
        st = Stream(graph)
        x = samples.astype(np.float32)
        t0 = time.perf_counter()
        out = np.asarray(st(x), dtype=np.float32)
        if len(out) != len(x):
            out = np.resize(out, len(x))
        elapsed = time.perf_counter() - t0
        if not np.isfinite(out).all():
            raise ValueError('Invalid output from ' + name)
        return out, elapsed

    yield 0, run
