"""Complete the same MT listening examples as v11."""
import sys

import soundfile as sf
from measure import Stream, root, signals, dataset

for name in sys.argv[1:]:
    run = Stream(root/(name+".onnx"))
    for row in dataset():
        f = row["file"]
        if row["group"] == "mt" and f in ("valid_0022_snr+00.wav", "valid_0050_snr+15.wav"):
            sf.write(root/"audio"/(name+"-"+f), run(signals(row)[0]), 48000, subtype="FLOAT")
