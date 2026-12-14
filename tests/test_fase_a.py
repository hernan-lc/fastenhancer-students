import unittest

import numpy as np
import torch

from scripts.fase_a.data import ROOT, V9, FS, mix, render, rts, rows, filters, Examples
from scripts.v3.common import hp, get_model


class Targets(unittest.TestCase):
    def test_delta(self):
        for p in [0, 19, 96, 220]:
            h = np.zeros(12000, np.float32)
            h[p] = .7
            h[p+4800] = .2
            if p:
                h[p-1] = -.25
            for rt in [.12, .15, .3, .7]:
                expected = h.copy()
                if rt > .15:
                    expected[p+4800] *= 10**(-.3*(1/.15-1/rt))
                k = rts(h, p, rt)
                np.testing.assert_allclose(k, expected, rtol=1e-6)
                x = np.zeros(FS, np.float32)
                x[1000] = 1
                for start in [100, 3000]:
                    w, t, d = render(x, (h, k, p, rt), start, 14400)
                    for z, ir in [(w, h), (t, expected), (d, np.eye(1, p+1, p)[0])]:
                        np.testing.assert_allclose(z, np.pad(ir, (1000, FS))[start:start+14400], atol=1e-6)
                    a, b, c, e = mix(w, None, 0, -15, t, d)
                    np.testing.assert_array_equal(a, b)
                    g = b[5800+p-start]/.2
                    for z, y in [(b, w), (c, t), (e, d)]:
                        np.testing.assert_allclose(z, g*y, atol=2e-6)

    @unittest.skipUnless(ROOT.is_dir(), "requires local v2 corpus")
    def test_partitions(self):
        for kind in ("clean", "noise", "rir"):
            a, b = [rows(kind, k) for k in ("train", "valid")]
            for key in ("sha256", "split_group"):
                self.assertTrue({r[key] for r in a}.isdisjoint(r[key] for r in b))
        for r in rows("rir", "train"):
            h, k, p, rt = filters(r)
            self.assertTrue(np.isfinite(rt) and rt > 0 and np.all(abs(k) <= abs(h)))
            np.testing.assert_array_equal(k[:p+1], h[:p+1])

    def test_stft(self):
        stft = get_model(hp("medium")).stft
        x = torch.zeros(1, FS)
        x[0, 1234] = 1
        y = stft.inverse(torch.view_as_complex(stft(x)))
        self.assertEqual(int(y.abs().argmax()), 1234)
        self.assertLess((x-y).abs().max().item(), .002)

    @unittest.skipUnless(ROOT.is_dir(), "requires local v2 corpus")
    def test_matched(self):
        a = Examples("valid", 67130414, FS)
        b = Examples("valid", 67130414, FS, True)
        for i in range(12):
            np.testing.assert_array_equal(a[i][0], b[i][0])


class Network(unittest.TestCase):
    def test_layout(self):
        from scripts.fase_a.layout import optimize
        torch.manual_seed(67130419)
        m = get_model(hp("medium"))
        fast = optimize(get_model(hp("medium")))
        fast.load_state_dict(m.state_dict())
        x = torch.randn(2, 3200)
        for training in (False, True):
            with torch.no_grad():
                a = m.train(training)(x)
                b = fast.train(training)(x)
            for y, z in zip(a, b):
                torch.testing.assert_close(y, z, rtol=1e-3, atol=2e-4)

    def test_loss(self):
        from scripts.fase_a.train import criterion, CompressedSTFT
        torch.manual_seed(67130420)
        m = get_model(hp("medium")).eval()
        x, t = torch.randn(2, 2, 3200)
        c = CompressedSTFT(1024, 320, 1024, "hann", compression=.3)
        y, z = m(x)
        ref = m.stft(t)
        loss = (.30*(z.norm(dim=-1)-ref.norm(dim=-1)).square().mean()
                + .20*(z-ref).square().mean() + .30*(c(y)-c(t)).square().mean()
                + .20*(y-t).abs().mean())
        out = criterion(m, c, x, t, False)
        torch.testing.assert_close(out, loss)
        out.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))


class Prediction(unittest.TestCase):
    def test_fir(self):
        from scripts.fase_a.fir import subtract, DELAY, HISTORY, WIDTH, TAPS
        torch.manual_seed(67130423)
        x = torch.randn(2, 12, 21, 2)
        a = torch.randn(2, 12//WIDTH, 21, TAPS, 2)
        history = torch.zeros(2, 12, HISTORY, 2)
        full, last = subtract(x, a, history)
        target = torch.view_as_complex(x).clone()
        for i in range(TAPS):
            d = HISTORY-i
            target[:, :, d:] -= (torch.view_as_complex(a[:, :, d:, i]).repeat_interleave(WIDTH, 1)
                                 * torch.view_as_complex(x[:, :, :-d]))
        torch.testing.assert_close(torch.view_as_complex(full), target)
        torch.testing.assert_close(full[:, :, :DELAY], x[:, :, :DELAY])
        for j in range(x.size(2)):
            y, history = subtract(x[:, :, j:j+1], a[:, :, j:j+1], history)
            torch.testing.assert_close(y, full[:, :, j:j+1])
        torch.testing.assert_close(history, last)

    def test_zero_head(self):
        from scripts.fase_a.fir import Filter
        torch.manual_seed(67130424)
        m = get_model(hp("medium")).eval()
        f = Filter(**hp("medium").model_kwargs).eval()
        f.load_state_dict(m.state_dict(), strict=False)
        x = torch.randn(2, 4800)
        torch.testing.assert_close(f(x), m(x))
        f(x)[0].square().mean().backward()
        self.assertTrue(f.predictor.weight.grad.abs().max() > 0)

    @unittest.skipUnless(V9.is_file(), "requires local v9 checkpoint")
    def test_cascade_frames(self):
        from scripts.fase_a.fir import Filter, StreamingFilter
        from scripts.stream_reference import aligned
        from scripts.v3.common import model
        torch.manual_seed(67130425)
        m = model("medium", V9)
        f = Filter(**hp("medium").model_kwargs, cascade=True)
        f.load_state_dict(m.state_dict(), strict=False)
        f.denoiser.load_state_dict(m.state_dict())
        f.stft.pad_mode = "constant"
        f.train()
        self.assertFalse(f.denoiser.training)
        self.assertTrue(all(not p.requires_grad for p in f.denoiser.parameters()))
        f.eval()
        with torch.no_grad():
            f.predictor.weight.normal_(std=.001)
            stream = StreamingFilter(**hp("medium").model_kwargs, cascade=True).eval()
            stream.load_state_dict(f.state_dict())
            x = torch.randn(1, 320*21)*.05
            ref = aligned(f, x)
            cache = stream.initialize_cache(x)
            a, b = stream.stft.initialize_cache(x)
            out = []
            for frame in torch.nn.functional.pad(x, (0, 960)).split(320, 1):
                spec, a = stream.stft(frame, a)
                z, *cache = stream(spec, *cache)
                y, b = stream.stft.inverse(z, b)
                out.append(y)
            torch.testing.assert_close(torch.cat(out, 1)[:, 704:704+x.size(1)], ref,
                                       rtol=.001, atol=1e-5)
