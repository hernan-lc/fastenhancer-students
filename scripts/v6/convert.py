import os
import sys
from pathlib import Path

import bench
import torch
from common import init, state

root = Path(os.environ["V"])
bench.w = root
for name in sys.argv[1:]:
    if name in ("medium", "large"):
        torch.save(state(init(name, "pub")), root / (name + ".pth"))
    bench.bench(name, export_only=True, producer="student-v6")
