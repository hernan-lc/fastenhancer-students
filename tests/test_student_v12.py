"""Large framing and equivalence of accumulated direct gradients."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.stream_reference import aligned


class LargeDirect(unittest.TestCase):
    def test_last_frame_and_delay(self):
        class Probe:
            stft = SimpleNamespace(n_fft=1024, hop_size=200, pad_mode="constant")

            def __call__(self, x):
                self.padded = x
                return (x,)

        for length in [1, 176, 177, 199, 200, 48000, 48001]:
            probe = Probe()
            x = torch.ones(1, length, requires_grad=True)
            y = aligned(probe, x)
            torch.testing.assert_close(x, y)
            y.sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))
            padded = torch.nn.functional.pad(probe.padded, (512, 512))
            self.assertEqual(padded.nonzero()[0, 1].item(), 824)
            frames = padded.unfold(-1, 1024, 200)
            required = (length+824+199)//200
            self.assertGreaterEqual(frames.shape[1], required)
            self.assertTrue(frames[:, required-1].any())

    @patch.dict(os.environ, B="unused")
    def test_accumulated_direct_loss(self):
        from scripts.v10.train import objective
        g = torch.Generator().manual_seed(7)
        x, room, vi, dry = torch.randn(4, 16, 2400, generator=g)*.05
        pause = torch.zeros_like(x)
        pause[::2, :480] = 1
        clean, mute, direct = torch.eye(4)[:3].repeat(1, 4)

        def gradient(micro):
            scale = torch.tensor(.9, requires_grad=True)
            for i in range(0, 16, micro):
                s = slice(i, i+micro)
                loss, _ = objective(scale*x[s], x[s], room[s], vi[s], dry[s], pause[s],
                                    clean[s], mute[s], .85, direct[s])
                (loss*(micro/16)).backward()
            return scale.grad

        for micro in [4, 8]:
            torch.testing.assert_close(gradient(micro), gradient(16))
