import torch
from common import state
from grid import path, evaluate


def refine():
    for k, beta in [(4, 25), (4, 50), (6, 50), (6, 75)]:
        a = state(path(f"small-a{k}"))
        b = state(path(f"small-a{k}-cal"))
        name = f"small-a{k}-partial{beta}"
        for key in a:
            if key.endswith(("running_mean", "running_var")):
                a[key] = torch.lerp(a[key], b[key], beta / 100)
        torch.save({"model": a}, path(name))
        yield name
    for size, scale, shift in [
        ("base", 1.5, 0),
        ("base", 2, 0),
        ("tiny", 0.5, 0.06),
        ("tiny", 0.75, 0.09),
        ("tiny", 1, 0.12),
    ]:
        start, rf, pub = [state(path(size + "-" + tag)) for tag in ("v2", "rf", "pub")]
        name = f"{size}-rf{int(100*scale)}"
        for key, t in start.items():
            if not key.endswith(("running_mean", "running_var", "num_batches_tracked")):
                start[key] = torch.lerp(t, rf[key], scale) + shift * (pub[key] - t)
        torch.save({"model": start}, path(name))
        yield name


if __name__ == "__main__":
    evaluate(refine(), True)
