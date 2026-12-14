"""Localize inherited Large discrepancies without overwriting the benchmark."""
import json

import numpy as np
import torch
import onnx
import onnxruntime as ort
from common import hp, model, write
from export_onnx import Model
from measure import Stream, dataset, metrics, root, signals
from stream_reference import aligned


def error(x):
    return dict(max_abs=float(abs(x).max()), rms=float(np.mean(x*x)**.5),
                argmax=int(abs(x).argmax()))


def external_fft(stream, window):
    graph = onnx.load(root / "large.onnx")
    node = next(n for n in graph.graph.node if n.op_type == "DFT")
    graph.graph.input.append(onnx.helper.make_tensor_value_info(
        node.output[0], onnx.TensorProto.FLOAT, [1, 513, 2]))
    graph.graph.node.remove(node)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    session = ort.InferenceSession(graph.SerializeToString(), opt, providers=["CPUExecutionProvider"])
    key = session.get_inputs()[-1].name

    class Session:
        def run(self, outputs, inputs):
            frame = np.concatenate([inputs["cache_in_0"], inputs["wav_in"]], 1)
            spec = torch.fft.rfft(torch.from_numpy(frame) * window)
            inputs[key] = torch.view_as_real(spec).numpy()
            return session.run(outputs, inputs)

    stream.session = Session()
    return stream


@torch.no_grad()
def diagnose():
    report = {}
    stream = Stream(root / "large.onnx")
    h, d = stream.hop, stream.delay
    full = model("large", root / "large.pth").eval()
    cached = Model(hp("large")).eval()
    cached.model.load_state_dict(full.state_dict())
    cached.model.remove_weight_reparameterizations()
    hybrid = external_fft(Stream(root / "large.onnx"), cached.model.stft.window)
    parity = json.loads((metrics / "large.cpu.json").read_text())["parity"]
    for r in dataset():
        name = r["file"]
        if name not in parity or parity[name]["rms"] < 1e-5:
            continue
        x = signals(r)[0]
        y = stream(x)
        ref = aligned(full, torch.from_numpy(x[None])).numpy()[0]
        cache = cached.initialize_cache(torch.zeros(1))
        frames = []
        for frame in np.pad(x, (0, d+(-(len(x)+d) % h))).reshape(-1, 1, h):
            out, *cache = cached(torch.from_numpy(frame), *cache)
            frames.append(out)
        z = torch.cat(frames, 1).numpy()[0, d:d+len(x)]
        report[name] = dict(torch_fft_ort_full=error(hybrid(x)-ref), onnx_full=error(y-ref), cached_full=error(z-ref),
                            onnx_cached=error(y-z), interior=error((y-ref)[1024:-1024]))
    write(metrics / "large-diagnostic.json", report)


if __name__ == "__main__":
    diagnose()
