import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.v8 import train


class DirectTraining(unittest.TestCase):
    def test_schedule(self):
        self.assertAlmostEqual(train.schedule(64), 8e-7, places=12)
        self.assertAlmostEqual(train.schedule(1984), 8e-8, places=12)
        self.assertTrue(all(train.schedule(i) > train.schedule(i+1) for i in range(64, 1984)))

    def test_pause_and_level(self):
        x = torch.ones(1, 4096)
        zero = torch.zeros(1)
        z = .4 * x
        def loss(mask, clean=zero):
            return train.objective(z, x, x, x, x, mask, clean, zero, False)[0]
        base = loss(x*0)
        self.assertGreater(loss(x), base)
        self.assertGreater(loss(x*0, zero+1), base)

    def test_silence(self):
        x = torch.zeros(1, 4096)
        z = x.clone().requires_grad_()
        loss, _ = train.objective(z, x, x, x, x, x, torch.zeros(1), torch.ones(1), True)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertFalse(z.grad.any())

    def test_reserved_gap(self):
        with self.assertRaises(AssertionError):
            train.example(dict(index=7680, file="distill_007680.wav", start=0))

    @patch("scripts.v8.train.check", return_value="pause_mix")
    @patch("scripts.v8.train.digest", return_value="ok")
    def test_recovered_targets(self, digest, check):
        r = dict(index=8192, file="distill_008192.wav", start=10000,
                 pause=[12000, 25000], original="ok")
        x = np.ones(24000, np.float32)
        signals = [x, x*2, np.stack([x*3, x*4], 1)]
        with patch("scripts.v8.train.sf.read", side_effect=[(s, 48000) for s in signals]):
            _, room, teacher, dry, pause, *_ = train.example(r)
        np.testing.assert_array_equal(room, 3*x)
        np.testing.assert_array_equal(teacher, 2*x)
        np.testing.assert_array_equal(dry, 4*x)
        np.testing.assert_array_equal(np.flatnonzero(pause), np.arange(2000, 15000))

    def test_guard_mask(self):
        x = torch.ones(2, 4096)
        zero = torch.zeros(2)
        mask = x*0
        mask[0, 10:30] = 1
        z = torch.full_like(x, .25, requires_grad=True)
        loss, _ = train.guard_loss(z, x, z.detach(), z.detach(), x, mask, zero,
                                   torch.tensor([0., 1.]))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad[0, 10:30] > 0).all())
        self.assertFalse(z.grad[0, 30:].any())
        self.assertTrue((z.grad[1] > 0).all())
