"""Vary the published contribution independently in each region."""

from common import state
from grid import path, evaluate
import torch


def region():
    a, rf, pub = [state(path("tiny-" + tag)) for tag in ("v2", "rf", "pub")]
    for group in ("enc", "rf", "dec", "noenc", "norf", "nodec", "enc75"):
        sd = a.copy()
        for key, t in a.items():
            if key.endswith(("running_mean", "running_var", "num_batches_tracked")):
                continue
            if group == "enc75":
                shift = 0.075 if key.startswith("enc") else 0
            else:
                selected = key.startswith(group.removeprefix("no")) != group.startswith(
                    "no"
                )
                shift = 0.1 if selected else 0
            sd[key] = torch.lerp(t, rf[key], 0.75) + shift * (pub[key] - t)
        name = "tiny-shift-" + group
        torch.save({"model": sd}, path(name))
        yield name


if __name__ == "__main__":
    evaluate(region(), True)
