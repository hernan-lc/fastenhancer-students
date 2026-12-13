"""Enhance a 48 kHz wav file with a student ONNX model in streaming mode.

Usage: python enhance_file.py model.onnx input.wav output.wav
Requires: numpy, onnxruntime, soundfile.
"""
import sys

import numpy as np
import soundfile as sf

from streaming import Stream


def main():
    model_path, in_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    x, sr = sf.read(in_path)
    assert sr == 48000, f"expected 48 kHz mono, got {sr}"
    if x.ndim > 1:
        x = x.mean(axis=1)
    stream = Stream(model_path)
    y = stream(x.astype(np.float32))
    sf.write(out_path, y, 48000)
    print(f"written {out_path}")


if __name__ == "__main__":
    main()
