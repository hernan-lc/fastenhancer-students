import os
import unittest
from unittest.mock import patch

import torch

with patch.dict(os.environ, B=os.environ.get("B", os.path.expanduser("~/artifacts/student-v8"))):
    from scripts.v9 import train


class ContextTraining(unittest.TestCase):
    def test_tail_weight(self):
        x = torch.ones(1, 4800)
        zero = torch.zeros(1)
        def pressure(room, mask):
            return train.objective(.2*x, x, room, x, x, mask, zero, zero)[0]
        tail = pressure(x, x) - pressure(x, 0*x)
        quiet = pressure(0*x, x) - pressure(0*x, 0*x)
        self.assertGreater(tail, 0)
        self.assertGreater(quiet, 10*tail)

    def test_level_pressure_increases_for_severe_attenuation(self):
        x = torch.ones(1, 4800)
        zero = torch.zeros(1)
        def pressure(gain, clean):
            return train.objective(gain*x, x, x, x, x, x*0, zero+clean, zero)[0]
        self.assertEqual(pressure(1, 1), 0)
        self.assertGreater(pressure(.1, 1)-pressure(.1, 0),
                           pressure(.6, 1)-pressure(.6, 0))

    def test_silence(self):
        x = torch.zeros(1, 4800)
        z = x.clone().requires_grad_()
        loss, _ = train.objective(z, x, x, x, x, x, torch.zeros(1), torch.ones(1))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertFalse(z.grad.any())

    def test_gap(self):
        with self.assertRaises(AssertionError):
            train.example(dict(index=7680, file="distill_007680.wav", start=0))

    def test_split_preserves_batch_order_and_resets(self):
        from types import SimpleNamespace
        from scripts.v9 import reset
        x = torch.arange(96000).reshape(2, 48000)
        model = SimpleNamespace(stft=SimpleNamespace(hop_size=320))
        with patch.object(reset, "aligned", side_effect=lambda m, y: y - y[:, :1]):
            out = reset.halves(model, x)
        self.assertTrue(torch.equal(out, x % 24000))
