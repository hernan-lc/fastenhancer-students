"""Recover preservation by moving learned parameters towards published weights."""

import torch
from common import state
from grid import path, evaluate


def mix():
    for size in ("tiny", "base"):
        a, b, pub = [state(path(size + "-" + k)) for k in ("v2", "v3", "pub")]
        for scale, shift, enc in [
            (50, 9, True),
            (50, 6, False),
            (75, 12, False),
            (75, 14, True),
            (100, 18, False),
        ]:
            sd = a.copy()
            for k, t in a.items():
                if k.endswith(("num_batches_tracked", "running_mean", "running_var")):
                    continue
                factor = 0 if not enc and k.startswith("enc") else scale / 100
                sd[k] = torch.lerp(t, b[k], factor) + (shift / 100) * (pub[k] - t)
            name = f"{size}-mix{scale}-{shift}"
            torch.save({"model": sd}, path(name))
            yield name


if __name__ == "__main__":
    evaluate(mix(), True)
