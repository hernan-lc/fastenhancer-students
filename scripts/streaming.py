"""Cached waveform graphs with an arbitrary sample delay."""
import numpy as np
import onnxruntime as ort


class Stream:
    def __init__(self, path):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        wav, *states = self.session.get_inputs()
        self.hop = wav.shape[1]
        self.delay = states[0].shape[1]
        assert states[1].shape == [1, self.delay]
        assert self.session.get_outputs()[0].shape == [1, self.hop]
        self.keys = [wav.name] + [s.name for s in states]
        self.blank = [np.zeros(s.shape, np.float32) for s in states]

    def __call__(self, x):
        h, d = self.hop, self.delay
        tail = d + (-(len(x) + d) % h)
        frames = np.pad(x, (0, tail)).reshape(-1, 1, h)
        cache = self.blank
        output = np.empty_like(frames)
        for i, frame in enumerate(frames):
            feed = dict(zip(self.keys, [frame, *cache], strict=True))
            output[i], *cache = self.session.run(None, feed)
        assert np.isfinite(output).all()
        return output.ravel()[d:d + len(x)]
