"""Audit level changes on every clean-only clip without any gain correction."""
import csv
import json

import numpy as np
import soundfile as sf
from common import sha, paths
from measure import dataset, signals, root, metrics, Stream
from results import names, variants

folder = root / "clean-audit"
folder.mkdir(exist_ok=True)
meta = paths["edges"][0].parent / "manifest.jsonl"
assert sha(meta) == "a4302f598243da6b13645e32736174df3ede55e9177e359f2244a4ea8b6828e9"
records = {r["name"]: r for r in map(json.loads, meta.open())}
rows = []
for name in ["vi", *names, *variants]:
    run = None if name == "vi" else Stream(root / (name + ".onnx"))
    for row in dataset():
        if row["group"] != "edges" or "clean_only" not in row["file"]:
            continue
        file = row["file"]
        info = records[file[:-4]]
        assert info["split"] == "valid"
        x, ref, *_ = signals(row)
        np.testing.assert_array_equal(x, ref)
        if run is None:
            y = np.load(root / "work/vi" / ("edges" + file + ".npy"))
            sf.write(folder / ("ref-" + file), x, 48000, subtype="FLOAT")
        else:
            y = run(x)
        sf.write(folder / (name + "-" + file), y, 48000, subtype="FLOAT")
        rows.append(dict(model=name, file=file, rir=info["rir"],
                         gain_db=float(10*np.log10(np.mean(y*y)/np.mean(x*x))),
                         correlation=float(np.corrcoef(x, y)[0, 1]),
                         rms_error=float(np.mean((x-y)**2)**0.5)))
assert len(rows) == 96
with (metrics / "clean.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(meta, sha(meta))
