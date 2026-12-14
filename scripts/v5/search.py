"""Local, region-wide perturbations with shared calibration batches."""

import numpy as np
import torch
from collections import Counter
from common import model, read, state, write
from pairs import check, records
from run_model import checked, out, work, ev


def load(n):
    return state(checked(f"work/{n}.pth"))


def mix(a, b, f, prefix="", bn=False):
    def active(k):
        return (
            k.startswith(prefix)
            and k.endswith(("running_mean", "running_var")) == bn
            and a[k].is_floating_point()
        )

    return {k: torch.lerp(t, b[k], f) if active(k) else t for k, t in a.items()}


def inputs():
    rows = list(records())
    result = {}
    for tag in ("uniform", "balanced"):
        rng = np.random.default_rng(935)
        if tag == "uniform":
            ids = rng.choice(len(rows), 512, replace=False)
        else:
            cases = np.array([r["case"] for r, x, y in rows])
            ids = np.concatenate(
                [
                    rng.choice(
                        np.flatnonzero(cases == c),
                        102 + int(c in ("speech_noise", "pause_mix")),
                        replace=False,
                    )
                    for c in sorted(set(cases))
                ]
            )
            rng.shuffle(ids)
        chosen = [rows[i] for i in ids]
        counts = Counter(map(check, chosen))
        write(
            out / (tag + ".json"),
            dict(
                counts=counts,
                inputs=[
                    {k: r[k] for k in ("index", "case", "sha256", "teacher_sha256")}
                    for r, x, y in chosen
                ],
            ),
        )
        result[tag] = torch.tensor(
            np.stack([read(x)[:49152] for r, x, y in chosen]), device="cuda"
        ).split(32)
    return result


@torch.no_grad()
def calibrate(batches):
    m = model("base", checked("work/base-rf.pth")).eval().cuda()
    for layer in m.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    for x in batches:
        m(x)
    return m.cpu().state_dict()


def variants():
    t, e, h, v = map(
        load, ["tiny-rf50", "tiny-shift-enc", "tiny-shift-enc75", "tiny-v3"]
    )
    yield "tiny-control", t
    for key, b in [("enc", e), ("enc75", h)]:
        yield "tiny-half-" + key, mix(t, b, 0.5)
    yield "tiny-rfplus", mix(t, v, 0.25, "rf")
    yield "tiny-dec10", mix(t, v, 0.1, "dec")
    yield "tiny-combo", mix(mix(t, h, 0.4), v, 0.08, "dec")
    s, p, z = map(load, ["small-cal-enc", "small-a4-partial50", "small-v3"])
    yield "small-control", s
    yield "small-back25", mix(s, z, 0.25, "enc", True)
    yield "small-front", mix(s, z, 1, "encoder.2", True)
    yield "small-deep", mix(s, z, 1, "enc_pre", True)
    yield "small-cross", mix(mix(s, z, 0.25, "enc", True), p, 0.25, "rf", True)
    yield "small-dec", mix(s, p, 0.25, "dec", True)
    a, b = map(load, ["base-v2", "base-rf"])
    yield "base-control", b
    for scale in (0.5, 0.75, 1.25):
        yield f"base-scale{int(scale*100)}", mix(a, b, scale)
    for tag, batches in inputs().items():
        target = calibrate(batches)
        for region in ("enc", "rf", "dec"):
            yield f"base-{tag}-{region}", mix(b, target, 0.1, region, True)


def screen(items):
    ev.a = out / "screen"
    data = ev.data
    ev.data = lambda g: data(g)[:: 16 if g == "teacher" else 1]
    for name, sd in items:
        torch.save({"model": sd}, work / (name + ".pth"))
        ev.evaluate(name)


if __name__ == "__main__":
    screen(variants())
