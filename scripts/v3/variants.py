"""Interpolation relative to each initialization. Include BN running statistics."""

import sys

import torch
from common import state, w


def variants(epoch, extra_only=False):
    for size in ("tiny", "base", "small"):
        for objective in (
            ["hybrid", "copy"] if size == "base" and epoch == 1 else ["hybrid"]
        ):
            name = f"{size}-{objective}-{epoch}"
            if not extra_only:
                yield name
            start = "pub" if size == "small" else "v2"
            base = state(w / f"{size}-{start}.pth")
            ft = state(w / f"{name}.pth")
            assert ft.keys() == base.keys()
            grid = {} if extra_only else {"half": 0.5}
            if name == "base-hybrid-1":
                grid.update(q25=0.25, q75=0.75)
            for tag, alpha in grid.items():
                out = {
                    k: torch.lerp(base[k], v, alpha) if v.is_floating_point() else v
                    for k, v in ft.items()
                }
                torch.save({"model": out}, w / f"{name}-{tag}.pth")
                yield name + "-" + tag


if __name__ == "__main__":
    print(" ".join(variants(int(sys.argv[1]), "--extra-only" in sys.argv)))
