"""Equivalent training-only layouts for cuDNN and attention on T4."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from models.fastenhancer.default.model import Attention, ChannelsLastBatchNorm


def norm(self, x):
    if x.ndim == 4:  # T,B,F,C -> T,C,B,F
        z = x.permute(0, 3, 1, 2)
    else:
        z = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
    if self.training:
        self.num_batches_tracked.add_(1)
    y = F.batch_norm(z, self.running_mean, self.running_var, self.weight,
                     self.bias, self.training, self.momentum, self.eps)
    return y.permute(0, 2, 3, 1) if x.ndim == 4 else y.squeeze(2)


def conv(self, x):
    x = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
    return F.conv2d(x, self.weight.unsqueeze(2), self.bias,
                    padding=(0, self.padding[0])).squeeze(2)


def attention(self, x):
    # Keep the original scale despite padding each head to a multiple of 8.
    b, f, _ = x.shape
    n = self.channels
    qkv = self.qkv(x).reshape(b, f, self.num_heads, 3, n)
    q, k, v = F.pad(qkv, (0, -n % 8)).transpose(1, 2).unbind(3)
    out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
    return out[..., :n].transpose(1, 2).reshape(b, f, -1)


def optimize(m):
    for layer in m.modules():
        if type(layer) in (nn.BatchNorm1d, ChannelsLastBatchNorm):
            assert layer.momentum is not None and layer.track_running_stats
            layer.forward = MethodType(norm, layer)
        elif type(layer) is nn.Conv1d:
            assert layer.stride == layer.dilation == (1,) and layer.groups == 1
            layer.forward = MethodType(conv, layer)
        elif isinstance(layer, Attention):
            layer.forward = MethodType(attention, layer)
    return m
