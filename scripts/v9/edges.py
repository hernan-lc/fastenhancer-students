"""Disentangle noise before speech from release after the valid target cuts off."""
import csv
import sys

import numpy as np
import soundfile as sf
from measure import Stream, dataset, root, metrics, signals


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


rows = [(r["file"], signals(r)) for r in dataset() if r["group"] == "edges"
        and ("pause" in r["file"] or "0009_clean" in r["file"] or "0024_clean" in r["file"])]
with (metrics / "pause_regions.csv").open("w") as f:
    out = csv.writer(f)
    out.writerow(["name", "file", "before_500ms", "after_first100ms", "after_last400ms", "official"])
    for name in ["small", "medium-blend-9-pad", "medium-spec-128", "medium-guard-64", *sys.argv[1:]]:
        run = Stream(root / (name + ".onnx"))
        for file, (x, room, *_) in rows:
            y = run(x)
            if "pause" in file:
                assert not room[:24000].any() and not room[-24000:].any()
                out.writerow([name, file, rms(y[:24000]), rms(y[-24000:-19200]),
                              rms(y[-19200:]), rms(y[room == 0])])
            else:
                for tag, wave in [(name, y), ("input", x)]:
                    sf.write(root / "audio" / f"{tag}-{file}", wave, 48000, subtype="FLOAT")
