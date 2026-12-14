"""Diagnostic at fixed weights. Remove predictor after fitting the joint model."""
import sys

import torch

from scripts.fase_a.data import OUT
from scripts.fase_a.export import export, check
from scripts.fase_a.evaluate import evaluate


def without_filter(name):
    assert name in ("fir", "fir-dry")
    ck = torch.load(OUT/(name+".pth"), map_location="cpu", weights_only=True)
    del ck["predictor.weight"], ck["predictor.bias"]
    tag = name+"-off"
    torch.save(ck, OUT/(tag+".pth"))
    export(tag)
    check(tag)
    evaluate(tag)
    for ext in (".pth", ".onnx"):
        (OUT/(tag+ext)).unlink()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        without_filter(name)
