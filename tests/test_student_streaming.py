"""Sample-exact checks for the cached waveform harness."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.streaming import Stream
from scripts.stream_reference import aligned


class Delay:
    def __init__(self, hop):
        self.hop = hop
        self.frames = 0

    def get_inputs(self):
        return [SimpleNamespace(name=k, shape=[1, n]) for k, n in (
            ("wav_in", self.hop), ("analysis", 1024-self.hop),
            ("synthesis", 1024-self.hop))]

    def get_outputs(self):
        return [SimpleNamespace(shape=[1, self.hop])]

    def run(self, _, feed):
        self.frames += 1
        x = np.concatenate((feed["analysis"], feed["wav_in"]), axis=1)
        return x[:, :self.hop], x[:, self.hop:], feed["synthesis"]


class TestStudent(unittest.TestCase):
    def test_all_phases_and_cache_reset(self):
        for h in (512, 320, 200):
            session = Delay(h)
            with patch("scripts.streaming.ort.InferenceSession", return_value=session):
                run = Stream("unused")
            for n in range(1, 2*h+2):
                x = np.arange(1, n+1, dtype=np.float32)
                session.frames = 0
                np.testing.assert_array_equal(run(x), x)
                self.assertEqual(session.frames, (n + 1024 - h + h - 1) // h)

    def test_reference_frame_grid(self):
        # Probe the first sample of every new hop using a centered STFT grid.
        for h in (512, 320, 200):
            class Probe:
                stft = SimpleNamespace(n_fft=1024, hop_size=h, pad_mode="constant")

                def __call__(self, x):
                    frames = torch.nn.functional.pad(x, (512, 512)).unfold(1, 1024, h)
                    self.first = frames[:, :, 1024-h]
                    return (x,)

            probe = Probe()
            x = torch.arange(1, 4111)[None]
            torch.testing.assert_close(aligned(probe, x), x)
            expected = x[:, ::h]
            torch.testing.assert_close(probe.first[:, :expected.shape[1]], expected)
