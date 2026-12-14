import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.v7 import train
from scripts.v7.headroom import attenuate, gain


class MediumTraining(unittest.TestCase):
    def test_schedule(self):
        self.assertAlmostEqual(train.schedule(1), 1e-7, places=12)
        self.assertAlmostEqual(train.schedule(40), 4e-6, places=12)
        self.assertAlmostEqual(train.schedule(640), 4e-7, places=12)
        self.assertTrue(all(train.schedule(i) > train.schedule(i+1) for i in range(40, 640)))

    @patch("scripts.v7.train.check")
    @patch("scripts.v7.train.digest", return_value="ok")
    def test_targets(self, digest, check):
        r = dict(file="distill_000001.wav", index=1, start=1200, original="ok")
        x = np.ones(48000, np.float32)
        check.return_value = "speech_noise"
        with patch("scripts.v7.train.sf.read", side_effect=[(x, 48000), (2*x, 48000), (3*x, 48000)]):
            np.testing.assert_allclose(train.pair(r, True)[1], 2.8*x)
        with patch("scripts.v7.train.sf.read", side_effect=[(x, 48000), (2*x, 48000)]):
            np.testing.assert_array_equal(train.pair(r, False)[1], 2*x)
        with patch("scripts.v7.train.sf.read", return_value=(x, 48000)):
            check.return_value = "noise_only"
            self.assertFalse(train.pair(r, False)[1].any())
            check.return_value = "clean_only"
            np.testing.assert_array_equal(train.pair(r, True)[1], x)
        with self.assertRaises(AssertionError):
            train.pair(dict(r, index=7680, file="distill_007680.wav"), True)

    @patch("scripts.v7.train.check")
    def test_pause_crop(self, check):
        row = dict(file="distill_008192.wav", index=8192, case="pause_mix",
                   start=12000, pause=[30000, 41000])
        with patch("scripts.v7.train.sf.read", return_value=(np.ones(48000), 48000)):
            _, y, mask = train.edge_pair(row)
        self.assertFalse(y.any())
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(18000, 29000))

    def test_linear_mask_scaling(self):
        w = {f"dec_post.3.{k}": torch.ones(1) for k in ("bias", "scale", "weight")}
        attenuate(w)
        self.assertEqual(w["dec_post.3.weight"].item(), 1)
        for k in ("bias", "scale"):
            self.assertAlmostEqual(w[f"dec_post.3.{k}"].item() ** (1/.3), gain, places=6)
