"""Direct-path target and cross-correlation diagnostics at 48 kHz."""
import numpy as np
from scipy.signal import correlate


def render(clean, h, gain):
    p = int(abs(h).argmax())
    direct = np.where(abs(np.arange(len(h))-p) <= 96, h, 0)
    dry = np.convolve(clean, direct[:p+97])[:len(clean)] * gain
    return dry, direct, p


def corr(x, y):
    x, y = [v.astype(float) - v.mean(dtype=float) for v in (x, y)]
    c = correlate(y, x, method="fft") / max(np.linalg.norm(x)*np.linalg.norm(y), 1e-20)
    k = abs(c).argmax()
    return [int(k+1-len(x)), float(c[k]), float(c[len(x)-1])]
