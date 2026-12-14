"""Diagnostic only. Keep the inherited deployment graph unchanged."""
import json

import numpy as np
import onnx
import torch
from common import model, write
from measure import Stream, dataset, metrics, root, signals
from stream_reference import aligned


def double_fft(name):
    graph = onnx.load(root / (name + ".onnx"))
    nodes = graph.graph.node
    i, dft = next((i, n) for i, n in enumerate(nodes) if n.op_type == "DFT")
    before = onnx.helper.make_node("Cast", [dft.input[0]], ["fft64"], to=onnx.TensorProto.DOUBLE)
    after = onnx.helper.make_node("Cast", ["spec64"], [dft.output[0]], to=onnx.TensorProto.FLOAT)
    dft.input[0], dft.output[0] = "fft64", "spec64"
    nodes.insert(i, before)
    nodes.insert(i+2, after)
    onnx.checker.check_model(graph)
    return graph


@torch.no_grad()
def test(name):
    path = root / "work" / (name + "-fft64.onnx")
    onnx.save(double_fft(name), path)
    stream = Stream(path)
    full = model(name.split("-")[0], root / (name + ".pth")).eval()
    parity = json.loads((metrics / (name + ".cpu.json")).read_text())["parity"]
    result = {}
    clips = [r for r in dataset() if r["file"] in parity]
    for r in sorted(clips, key=lambda r: -parity[r["file"]]["rms"]):
        x = signals(r)[0]
        diff = stream(x) - aligned(full, torch.from_numpy(x[None])).numpy()[0]
        row = dict(rms=float(np.mean(diff**2)**.5), max_abs=float(abs(diff).max()))
        result[r["file"]] = row
        write(metrics / (name + "-fft64.json"), result)
        if row["rms"] >= 1e-5 or row["max_abs"] >= 1e-3:
            break


if __name__ == "__main__":
    test("large")
