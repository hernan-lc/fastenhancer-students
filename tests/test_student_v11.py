import unittest

import numpy as np

from scripts.v11.direct import corr, render


class DirectPath(unittest.TestCase):
    def test_boundaries_delay_sign_and_gain(self):
        h = np.zeros(400, np.float32)
        h[[3, 4, 100, 196, 197]] = [.2, .3, -.8, .5, .6]
        x = np.zeros(500, np.float32)
        x[20] = 1
        dry, _, p = render(x, h, .25)
        expected = np.zeros_like(x)
        expected[[24, 120, 216]] = [.075, -.2, .125]
        np.testing.assert_array_equal(dry, expected)
        self.assertEqual(p, 100)
        self.assertEqual(corr(x, dry)[0], 100)
        self.assertLess(corr(x, dry)[1], 0)

    def test_identity_and_causal_crop(self):
        x = np.arange(1024, dtype=np.float32)
        dry, _, _ = render(x, np.array([1], np.float32), .5)
        np.testing.assert_array_equal(dry, x*.5)
        delayed, _, _ = render(x, np.array([0, 1], np.float32), 1.)
        np.testing.assert_array_equal(delayed[100:], x[99:-1])
