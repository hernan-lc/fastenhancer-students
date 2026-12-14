"""Move model parameters towards the cleanest Medium distillation state."""
import torch
from common import state
from measure import root

work = root / "work"
a = state(root / "medium.pth")
b = state(work / "medium-128.pth")
for denominator in (8, 4, 2):
    mixed = {}
    for k, v in a.items():
        if torch.equal(v, b[k]):
            mixed[k] = v
        else:
            assert v.is_floating_point()
            mixed[k] = torch.lerp(v, b[k], 1 / denominator)
    torch.save(mixed, work / f"medium-div{denominator}.pth")
