"""Delayed complex prediction in linear STFT space. History oldest first."""
import torch
from torch import nn
from torch.nn import functional as F

from functional import STFT
from models.fastenhancer.default.model import Model, ONNXModel

TAPS = 8
DELAY = 3
HISTORY = TAPS+DELAY-1
WIDTH = 4


def subtract(x, coefficients, history):
    # x: B,F,T,2. a: B,F/4,T,K,2. cache: B,F,H,2.
    b, f, t, _ = x.shape
    seq = torch.cat((history, x), dim=2)
    if t == 1:
        past = seq[:, :, :TAPS].unsqueeze(2)
    else:
        past = torch.stack([seq[:, :, i:i+t] for i in range(TAPS)], dim=3)
    past = past.reshape(b, f//WIDTH, WIDTH, t, TAPS, 2)
    real, imag = past.unbind(-1)
    ar, ai = coefficients.unsqueeze(2).unbind(-1)
    pred = torch.stack(((ar*real-ai*imag).sum(-1), (ar*imag+ai*real).sum(-1)), dim=-1)
    return x-pred.reshape_as(x), seq[:, :, -HISTORY:]


def compress(x):
    return x * torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-5).pow(-.7)


class Prediction:
    def __init__(self, *args, replace=False, cascade=False, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.input_compression == .3
        self.replace = replace
        self.denoiser = None
        if cascade:
            self.denoiser = ONNXModel(*args, **kwargs).eval().requires_grad_(False)
        self.predictor = nn.Conv1d(self.dec_post[0].out_channels, TAPS*2, 1)
        nn.init.zeros_(self.predictor.weight)
        nn.init.zeros_(self.predictor.bias)

    def train(self, mode=True):
        super().train(mode)
        if self.denoiser is not None:
            self.denoiser.eval()
        return self

    def remove_weight_reparameterizations(self):
        super().remove_weight_reparameterizations()
        if self.denoiser is not None:
            self.denoiser.remove_weight_reparameterizations()

    def initialize_cache(self, x):
        states = super().initialize_cache(x)
        if self.denoiser is not None:
            states = self.denoiser.initialize_cache(x) + states
        return states + [x.new_zeros(1, self.stft.n_fft//2, HISTORY, 2)]

    def enhance(self, x, history, *hidden, amp=False):
        b, f, t, _ = x.shape
        # Optional frozen v9 pass, sharing the analysis/synthesis grid only.
        first = []
        if self.denoiser is not None:
            n = len(self.denoiser.rf_block)
            denoised, *first = self.denoiser(F.pad(x, (0, 0, 0, 0, 0, 1)), *hidden[:n])
            hidden = hidden[n:]
            x = denoised[:, :-1]
        obs = compress(x)
        with torch.autocast("cuda", enabled=amp):
            feats, state = self.decoder_features(obs, *hidden)
            for layer in self.dec_post[:-1]:
                feats = layer(feats)
            a = self.predictor(feats)
            if not self.replace:
                mask = self.dec_post[-1](feats)
        a = a.float().transpose(1, 2).reshape(b, t, f//WIDTH, TAPS, 2).transpose(1, 2)
        residual, new_history = subtract(x, a, history)
        z = compress(residual)
        if not self.replace:
            mask = mask.float().reshape(b, t, 2, f).permute(0, 3, 1, 2)
            mr, mi = mask.unbind(-1)
            r, i = z.unbind(-1)
            z = torch.stack((r*mr-i*mi, r*mi+i*mr), dim=-1)
        return z, first + state + [new_history]


class Filter(Prediction, Model):
    def forward(self, x, amp=False):
        raw = STFT.forward(self.stft, x)[:, :-1]
        history = x.new_zeros(len(x), raw.shape[1], HISTORY, 2)
        z, _ = self.enhance(raw, history, amp=amp)
        return self.stft.inverse(torch.view_as_complex(z)), z


class StreamingFilter(Prediction, ONNXModel):
    def forward(self, spec, *cache):
        z, state = self.enhance(spec[:, :-1], cache[-1], *cache[:-1])
        linear = z * torch.linalg.vector_norm(z, dim=-1, keepdim=True).pow(1/.3-1)
        return F.pad(linear, (0, 0, 0, 0, 0, 1)), *state
