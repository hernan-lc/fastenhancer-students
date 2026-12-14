"""Supplementary interpolations. Percentages refer to the direct state."""
import sys

import torch
from common import state, write
from measure import root

work = root / "work"


def blend(number, direct, percent, anchor):
    a = state((root if anchor in ("medium", "medium-div2") else work) / (anchor + ".pth"))
    b = state(work / (direct + ".pth"))
    assert a.keys() == b.keys() and 0 < percent < 100
    mixed = {}
    for k, v in a.items():
        if torch.equal(v, b[k]):
            mixed[k] = v
        else:
            assert v.is_floating_point()
            mixed[k] = torch.lerp(v, b[k], percent / 100)
    name = f"medium-blend-{number}"
    torch.save(mixed, work / (name + ".pth"))
    write(work / (name + ".json"), dict(anchor=anchor, direct=direct, percent=percent))


if __name__ == "__main__":
    blend(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
