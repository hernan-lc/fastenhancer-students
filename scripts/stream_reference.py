"""Match the time grid of the streaming graph in full-waveform PyTorch."""
import torch.nn.functional as F


def aligned(model, x):
    n, h = model.stft.n_fft, model.stft.hop_size
    # First centered frame starts at -(n-h), not -n/2.
    offset = n // 2 - h
    assert offset >= 0 and model.stft.pad_mode == "constant"
    padded = F.pad(x, (offset, n // 2))
    return model(padded)[0][:, offset:offset + x.shape[-1]]
