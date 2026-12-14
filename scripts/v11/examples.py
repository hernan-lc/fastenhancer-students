"""Add the largest Medium Dry regression and strongest MT late residual."""
import sys

import numpy as np
import soundfile as sf
from measure import Stream, root, signals, dataset
from scripts.v10.controls import cache

names = ["medium-context-head-128", "small", *sys.argv[1:]]
for r in dataset():
    f = r["file"]
    if r["group"] != "mt" or f not in ("valid_0022_snr+00.wav", "valid_0050_snr+15.wav"):
        continue
    x, room, _, dry = signals(r)
    waves = dict(input=x, ref=room, dry=dry, vi=np.load(cache/("mt"+f+".npy")))
    for name in names:
        waves[name] = Stream(root/(name+".onnx"))(x)
    for tag, y in waves.items():
        sf.write(root/"audio"/(tag+"-"+f), y, 48000, subtype="FLOAT")
