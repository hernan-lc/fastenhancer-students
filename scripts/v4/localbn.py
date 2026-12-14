"""Test which region benefits from the measured statistics."""

import torch
from common import state
from grid import path, evaluate


def local():
    b = state(path("small-a4-cal"))
    for group in ("enc", "rf", "dec", "noenc", "norf", "nodec"):
        sd = state(path("small-v3"))
        for k in sd:
            if k.startswith(group.removeprefix("no")) != group.startswith(
                "no"
            ) and k.endswith(("running_mean", "running_var", "num_batches_tracked")):
                sd[k] = b[k]
        name = "small-cal-" + group
        torch.save({"model": sd}, path(name))
        yield name


if __name__ == "__main__":
    evaluate(local(), True)
