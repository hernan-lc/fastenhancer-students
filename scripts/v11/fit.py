"""In-sample mechanism check only, never used to rank checkpoints."""
import csv
import json
import sys

import numpy as np
from common import write
from evaluate_pairs import si_sdr
from measure import root, metrics, Stream
from scripts.v11.train import corrected


def measure(name):
    run = Stream(root/(name+".onnx"))
    hashes = {r["file"]: r["sha256"] for r in map(json.loads, (root/"alignment.jsonl").open())
              if "new_direct" in r}
    values = []
    with (metrics/(name+".fit.csv")).open("w") as f:
        out = csv.writer(f)
        out.writerow(["file", "loss", "si"])
        for r in map(json.loads, (root/"train.jsonl").open()):
            if r["file"] not in hashes:
                continue
            x, _, _, dry, *_ = corrected(r, hashes)
            y = run(x)
            loss = np.log1p(np.mean((y-dry)**2)/(.025*(np.mean(x*x)+1e-5)))
            values.append([loss, si_sdr(y, dry)])
            out.writerow([r["file"], *values[-1]])
    assert len(values) == 179
    return np.mean(values, axis=0).tolist()


if __name__ == "__main__":
    for model in sys.argv[1:]:
        write(metrics/(model+".fit.json"), measure(model))
