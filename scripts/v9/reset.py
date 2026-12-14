"""Matched control: interrupt the model at 0.5 s, keeping audio and loss fixed."""
from shutil import copyfile
from unittest.mock import patch

from scripts.stream_reference import aligned
from scripts.v9 import train


def halves(model, x):
    assert x.shape[1] == 48000 and 24000 % model.stft.hop_size == 0
    return aligned(model, x.reshape(-1, 24000)).reshape_as(x)


if __name__ == "__main__":
    folder = train.work / "reset"
    folder.mkdir(exist_ok=True)
    with patch.object(train, "aligned", halves), patch.object(train, "work", folder):
        train.train("balanced", 128)
    copyfile(folder / "medium-balanced-128.pth", train.work / "medium-reset-128.pth")
