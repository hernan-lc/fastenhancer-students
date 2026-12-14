"""Separate feature extraction, sequence modeling and synthesis."""

from common import state
from grid import path, evaluate
import torch


def blocks():
    for size in ("tiny", "base"):
        a = state(path(size + "-v2"))
        b = state(path(size + "-v3"))
        pub = state(path(size + "-pub"))
        for key in ("enc", "rf", "dec", "noenc", "norf", "nodec", "plus", "minus"):
            sd = {}
            for k, t in a.items():
                z = b[k]
                if not t.is_floating_point():
                    z = t
                elif key in ("plus", "minus"):
                    z = torch.lerp(t, z, 0.5)
                    if not k.endswith(("running_mean", "running_var")):
                        z = z + (0.15 if key == "plus" else -0.15) * (t - pub[k])
                elif k.startswith(key.removeprefix("no")) == key.startswith("no"):
                    z = t
                sd[k] = z if t.is_floating_point() else t
            name = size + "-" + key
            torch.save({"model": sd}, path(name))
            yield name


if __name__ == "__main__":
    evaluate(blocks(), True)
