"""Illustrate both extremes of the measured Large response."""
import json

import numpy as np
import soundfile as sf
from measure import root, metrics, dataset, signals, Stream
from scripts.v10.controls import cache

dry = json.loads((metrics/"effects.json").read_text())["large-direct-992"]["dry"]
runs = {name: Stream(root/(name+".onnx")) for name in ("large", "large-direct-992")}
for r in dataset():
    f = r["file"]
    if r["group"] == "mt" and f in [dry["best"], dry["worst"]]:
        x, room, _, target = signals(r)
        waves = {name: run(x) for name, run in runs.items()}
        waves.update(input=x, room=room, dry=target, vi=np.load(cache/("mt"+f+".npy")))
        for tag, y in waves.items():
            sf.write(root/"audio"/(tag+"-"+f), y, 48000, subtype="FLOAT")
