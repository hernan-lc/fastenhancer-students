"""Reuse v11's 179 in-sample diagnostics with inputs read only from v11."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from common import write
from evaluate_pairs import si_sdr
from measure import root, metrics, Stream
from scripts.v11 import train as direct
from scripts.v10.report import table


def measure(name):
    prev = direct.root = Path(os.environ["PREV"])
    run = Stream(root/(name+".onnx"))
    hashes = {r["file"]: r["sha256"] for r in map(json.loads, (prev/"alignment.jsonl").open())
              if "new_direct" in r}
    rows = []
    for r in map(json.loads, (prev/"train.jsonl").open()):
        if r["file"] in hashes:
            x, _, _, dry, *_ = direct.corrected(r, hashes)
            y = run(x)
            loss = np.log1p(np.mean((y-dry)**2)/(.025*(np.mean(x*x)+1e-5)))
            rows.append(dict(file=r["file"], loss=loss, si=si_sdr(y, dry)))
    assert len(rows) == 179
    table(name+".fit.csv", rows)
    write(metrics/(name+".fit.json"), np.mean([[r["loss"], r["si"]] for r in rows], axis=0).tolist())


if __name__ == "__main__":
    measure(sys.argv[1])
