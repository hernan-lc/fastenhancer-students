import os
import unittest
from unittest.mock import patch

import torch

with patch.dict(os.environ, B=os.environ.get("B", os.path.expanduser("~/artifacts/student-v8"))):
    from scripts.v10.train import objective


class TrainingLoss(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(1, 4800)
        self.zero = torch.zeros(1)

    def loss(self, y, teacher, *, pause=0., clean=0., alpha=.85, direct=None):
        return objective(y, self.x, self.x, teacher, .3*self.x, self.x*pause,
                         self.zero+clean, self.zero, alpha, direct)[0]

    def test_decay_only_penalizes_excess(self):
        for gain in (.1, .2, .3):
            y, t = gain*self.x, .2*self.x
            diff = self.loss(y, t, pause=1) - self.loss(y, t)
            # Cancel room-weighted quiet pressure by matching teacher to output.
            control = self.loss(y, y, pause=1) - self.loss(y, y)
            if gain > .2:
                self.assertGreater(diff-control, .1)
            else:
                torch.testing.assert_close(diff, control)

    def test_direct_dry_mask(self):
        y = .1*self.x
        baseline = self.loss(y, y)
        self.assertEqual(baseline, self.loss(y, y, direct=self.zero))
        self.assertGreater(self.loss(y, y, direct=self.zero+1), baseline)

    def test_clean_protection_independent_of_alpha(self):
        for gain in (.1, .9):
            y = gain*self.x
            torch.testing.assert_close(self.loss(y, self.x, clean=1, alpha=.5),
                             self.loss(y, self.x, clean=1, alpha=.85))
        self.assertGreater(self.loss(.1*self.x, self.x, clean=1), 30)

    def test_silence(self):
        x = self.x*0
        y = x.clone().requires_grad_()
        loss, _ = objective(y, x, x, x, x, x, self.zero, self.zero+1, .85, self.zero)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertFalse(y.grad.any())

    def test_dry_ratio(self):
        from scripts.v10.train import dry_ratio
        dry = torch.linspace(-1, 1, 4800)[None]
        torch.testing.assert_close(dry_ratio(dry, dry), dry_ratio(-2*dry, dry))
        self.assertLess(dry_ratio(dry, dry), dry_ratio(dry.square(), dry))
        zero = torch.zeros_like(dry, requires_grad=True)
        dry_ratio(zero, zero).sum().backward()
        self.assertFalse(zero.grad.any())

    def test_room_replacement(self):
        from scripts.v10.train import room_example
        import numpy as np
        item = (1, 2, 3, 4, 0, np.float32(0), np.float32(0))
        with patch("scripts.v10.train.example", return_value=item):
            row = dict(index=32, case="speech_noise", reverb=True)
            self.assertEqual(room_example(row), (2, 2, 2, 2, 0, 1, 0))
            self.assertIs(room_example(dict(row, index=8192)), item)
            self.assertIs(room_example(dict(row, reverb=False)), item)
