"""Interpolate between the 50% and 75% models with selective recalibration."""

import torch
from common import state
from grid import path, evaluate


def variants():
    for group in ("enc", "nodec"):
        a = state(path("small-cal-" + group))
        b = state(path("small-a6"))
        c = state(path("small-a6-cal"))
        for weight in (0.25, 0.5, 0.75):
            sd = {}
            for k, t in a.items():
                use = k.startswith("enc") if group == "enc" else not k.startswith("dec")
                z = c[k] if use else b[k]
                sd[k] = torch.lerp(t, z, weight) if t.is_floating_point() else t
            name = f"small-{group}-{int(weight*100)}"
            torch.save({"model": sd}, path(name))
            yield name


if __name__ == "__main__":
    evaluate(variants(), True)
