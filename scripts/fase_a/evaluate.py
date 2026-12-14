"""Frozen valid-only bank. All arms see identical float32 tensors."""
import json
import sys

import numpy as np
import soundfile as sf

from scripts.fase_a.data import OUT, V9, dev, END, FS, N, rms

SEED = 67130418
KINDS = ("room", "mix", "clean", "noise")
AUDIO = OUT/"audio"


def si(y, ref):
    x, z = [v.astype(float)-v.mean(dtype=float) for v in (ref, y)]
    proj = (x @ z) / (x @ x) * x
    return float(10*np.log10(((proj @ proj)+1e-12) / (((z-proj) @ (z-proj))+1e-12)))


def level(y, x):
    return float(20*np.log10(max(rms(y), 1e-12)/rms(x)))


def score(r, xs, ys):
    end = END + r["p"]
    tail = slice(end+4800, end+24000)
    stats = dict(i=r["i"], room=r["room"], snr=r["snr"], clip=0, peak=0.)
    for k, y in zip(KINDS, ys, strict=True):
        assert y.shape == (N,) and np.isfinite(y).all()
        stats["clip"] += int((abs(y) >= 1).sum())
        stats["peak"] = max(stats["peak"], float(abs(y).max()))
        if k == "room":
            stats.update(tail=rms(y[tail]), voice=level(y[:end], xs[k][:end]),
                         room_dry=si(y, xs["dry"]), voice_rms=rms(y[:end]))
            # Also reproduce the historical energy gates inside this window.
            mask = np.repeat(np.mean(xs[k][tail].reshape(-1,480)**2, 1)>1e-6, 480)
            if mask.any():
                stats["audible"] = rms(y[tail][mask])
        elif k == "mix":
            dry = si(y, xs["dry"])
            stats.update(pause=rms(y[tail]), dry=dry, gain=dry-si(xs[k], xs["dry"]),
                         preserve=si(y, xs["room"]))
        elif k == "clean":
            stats.update(err=rms(y-xs[k]), clean_db=level(y, xs[k]), clean_si=si(y, xs[k]))
        else:
            stats["noise"] = rms(y)
    return stats


def bank():
    data = list(dev(SEED, 140))
    assert len(data) == 140
    return data


def prepare():
    data = bank()
    (OUT/"valid.json").write_text(json.dumps([r for r, _ in data], indent=2))
    np.save(OUT/"vi-in.npy", np.stack([x[k] for _, x in data for k in KINDS]))


def evaluate(name):
    data = bank()
    assert [r for r, _ in data] == json.loads((OUT/"valid.json").read_text())
    if name == "vi":
        vi = np.load(OUT/"vi-out.npy", mmap_mode="r").reshape(len(data), len(KINDS), N)
    elif name != "input":
        from scripts.streaming import Stream
        run = Stream(V9.with_suffix(".onnx") if name == "v9" else OUT/(name+".onnx"))
    # Select examples exclusively by input tail energy, around p50, p80 and p95.
    order = np.argsort([rms(x["room"][END+r["p"]+4800:END+r["p"]+24000]) for r, x in data])
    AUDIO.mkdir(exist_ok=True)
    rows = []
    for i, (r, xs) in enumerate(data):
        if name == "vi":
            ys = vi[i]
        elif name == "input":
            ys = [xs[k] for k in KINDS]
        else:
            ys = [run(xs[k]) for k in KINDS]
        if i in order[[70, 112, 133]]:
            sf.write(AUDIO/f"{i:03d}-{name}.wav", ys[0], FS, subtype="FLOAT")
            if name == "input":
                sf.write(AUDIO/f"{i:03d}-reference.wav", xs["dry"], FS, subtype="FLOAT")
        rows.append(score(r, xs, ys))
    (OUT/(name+".scores.json")).write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(name, {k:np.mean([r[k] for r in rows]) for k in rows[0] if k not in ("room", "audible")})


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        prepare() if tag == "prepare" else evaluate(tag)
