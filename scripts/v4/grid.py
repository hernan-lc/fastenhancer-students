import sys, shutil
import numpy as np
import torch
from common import model, read, state
from pairs import records, v, work, out
from v3 import eval as ev


def path(name):
    return work / (name + ".pth")


def norms(m):
    return [
        b for b in m.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)
    ]


@torch.no_grad()
def calibrate(size, name, batches):
    m = model(size, path(name)).eval().requires_grad_(False).cuda()
    assert norms(m)
    for b in norms(m):
        b.reset_running_stats()
        b.momentum = None
        b.train()
    for x in batches:
        m(x)
    torch.save({"model": m.cpu().state_dict()}, path(name + "-cal"))


def grid():
    rows = list(records())
    rng = np.random.default_rng(935)
    batch = torch.tensor(
        np.stack(
            [
                read(rows[i][1])[:49152]
                for i in rng.choice(len(rows), 512, replace=False)
            ]
        ),
        device="cuda",
    )
    for size in ("tiny", "base", "small"):
        small = size == "small"
        base = size + ("-pub" if small else "-v2")
        for tag in (["pub"] if small else ["v2", "pub"]) + ["v3"]:
            name = size + "-" + tag
            shutil.copyfile(
                v / (size + ".pth" if tag == "v3" else "work/" + name + ".pth"),
                path(name),
            )
            yield name
        calibrate(size, base, batch.split(32))
        yield base + "-cal"
        start = state(path(base))
        target = state(
            v / "work" / (size + "-hybrid-" + ("1" if size == "tiny" else "3") + ".pth")
        )
        for k in ([2, 4, 6] if small else [1, 2, 3, 4]):
            name = f"{size}-a{k}"
            sd = {
                key: (
                    torch.lerp(start[key], val, k / 8)
                    if val.is_floating_point()
                    else val
                )
                for key, val in target.items()
            }
            torch.save({"model": sd}, path(name))
            yield name
            calibrate(size, name, batch.split(32))
            yield name + "-cal"
            for key in sd:
                if key.endswith(("running_mean", "running_var", "num_batches_tracked")):
                    sd[key] = start[key]
            torch.save({"model": sd}, path(name + "-bn"))
            yield name + "-bn"


def evaluate(names, screen):
    previous = ev.w, ev.a, ev.data
    ev.w = work
    ev.a = out
    if screen:
        ev.a = out / "screen"
        (ev.a / "metrics").mkdir(parents=True, exist_ok=True)
        orig = ev.data
        ev.data = lambda g: orig(g)[:: {"p232": 6, "teacher": 16}.get(g, 1)]
    try:
        for n in names:
            ev.evaluate(n)
    finally:
        ev.w, ev.a, ev.data = previous


if __name__ == "__main__":
    evaluate(grid() if len(sys.argv) == 1 else sys.argv[2:], sys.argv[1:2] != ["full"])
