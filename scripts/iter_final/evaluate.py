"""Measure all outputs at native length, compensated only for declared delay."""

import argparse
import json
from multiprocessing import get_context

import numpy as np
import soundfile as sf

from scripts.fase_a.data import END, FS, OUT, N, rms
from scripts.iter_final.bank import CACHE, PHASE, V9, ev, pairs, write
from scripts.streaming import Stream

AUDIO = OUT / "audio"


def graph(name):
    if name == "v9":
        return V9.with_suffix(".onnx")
    return (PHASE if name in ("rts", "dry") else OUT) / (name + ".onnx")


def examples(data, files):
    # Select by input only. Same reverb percentiles as Fase A.
    wet = np.argsort([rms(x["room"][END + r["p"] + 4800 : END + r["p"] + 24000]) for r, x in data])
    dry = sorted(files, key=lambda r: r["si"])
    return {
        "room": list(map(int, wet[[70, 112, 133]])),
        "p232": [dry[int(q * len(dry))]["file"] for q in (0.1, 0.5, 0.9)],
    }


def save(key, name, y):
    sf.write(AUDIO / f"{key}-{name}.wav", y, FS, subtype="FLOAT")


def worker(arg):
    name, rank, total, which = arg
    data = ev.bank()
    assert [r for r, x in data] == json.loads((OUT / "valid.json").read_text())
    files = json.loads((OUT / "p232.json").read_text())
    selection = examples(data, files)
    if name == "input":
        write(OUT / "examples.json", selection)
    if name not in ("input", "vi"):
        run = Stream(graph(name))
    results = {"scores": [], "p232": []}
    if which != "p232":
        if name == "vi":
            vi = np.load(CACHE / "vi-out.npy", mmap_mode="r").reshape(len(data), len(ev.KINDS), N)
        for i in range(rank, len(data), total):
            r, xs = data[i]
            ys = (
                vi[i]
                if name == "vi"
                else [xs[k] if name == "input" else run(xs[k]) for k in ev.KINDS]
            )
            results["scores"].append(ev.score(r, xs, ys))
            if i in selection["room"]:
                key = f"room-{i:03d}"
                save(key, name, ys[0])
                if name == "input":
                    save(key, "reference", xs["dry"])
            if i % (20 * total) == rank:
                print(name, "room", i, flush=True)
    if which != "room":
        for i, (file, x, t) in enumerate(pairs()):
            if i % total != rank:
                continue
            assert file == files[i]["file"] and len(x) == files[i]["frames"]
            if name == "vi":
                y = np.load(CACHE / (file + ".npy"))
            else:
                y = x if name == "input" else run(x)
            assert y.shape == t.shape and np.isfinite(y).all()
            results["p232"].append(
                {
                    "i": i,
                    "file": file,
                    "si": ev.si(y, t),
                    "clip": int((abs(y) >= 1).sum()),
                    "peak": float(abs(y).max()),
                    "level": ev.level(y, x),
                }
            )
            if file in selection["p232"]:
                save(file[:-4], name, y)
                if name == "input":
                    save(file[:-4], "reference", t)
            if i % (60 * total) == rank:
                print(name, "p232", i, flush=True)
    return results


def evaluate(name, jobs=1, which="all"):
    AUDIO.mkdir(exist_ok=True)
    inputs = [(name, j, jobs, which) for j in range(jobs)]
    if jobs == 1:
        parts = [worker(inputs[0])]
    else:
        with get_context("fork").Pool(jobs) as pool:
            parts = pool.map(worker, inputs)
    for kind in ("scores", "p232"):
        rows = sorted([r for part in parts for r in part[kind]], key=lambda r: r["i"])
        if rows:
            assert [r["i"] for r in rows] == list(range(140 if kind == "scores" else 393))
            write(OUT / f"{name}.{kind}.json", rows)
            key = "si" if kind == "p232" else "tail"
            print(name, kind, np.mean([r[key] for r in rows]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--which", choices=["room", "p232", "all"], default="all")
    evaluate(**vars(p.parse_args()))
