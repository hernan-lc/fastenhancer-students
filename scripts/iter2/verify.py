"""Verify audio against the exact streamed graph, indices, scores and checksums."""

import numpy as np
import onnx
import soundfile as sf

from scripts.fase_a.audit import sha
from scripts.fase_a.data import END, FS, OUT, rms
from scripts.iter2.bank import SEED, bank, ev, graph
from scripts.iter2.results import LIMITS, METRICS, read
from scripts.streaming import Stream


def audio(key, tag, x):
    y, sr = sf.read(OUT / "audio" / f"{key}-{tag}.wav", dtype="float32")
    assert sr == FS and y.shape == x.shape and np.isfinite(y).all()
    if tag in ("input", "reference"):
        np.testing.assert_array_equal(y, x)
    return y


def verify():
    s = read("summary.json")
    cases = bank.ev.bank()
    assert len(cases) == 140 and [r for r, x in cases] == read("valid.json")
    assert s["seed"] == SEED and s["limits"] == LIMITS
    files = read("p232.json")
    assert len(files) == 393 and all(f["file"].startswith("p232_") for f in files)
    ex = ev.examples(cases, files)
    assert ex == read("examples.json")
    dry = {name: (x, t) for name, x, t in bank.pairs() if name in ex["p232"]}
    assert len(dry) == 3
    assert sum(s["runs"]["recorrido"]["config"]["counts"].values()) == 160000
    assert s["runs"]["recorrido"]["verified_labels"] == 70000
    assert int((OUT / "teacher.log").read_text().strip().splitlines()[-1].split()[0]) == 70000
    for tag, stats in s["scores"].items():
        rows = read(tag + ".scores.json")
        assert [(r["i"], r["room"]) for r in rows] == [(m["i"], m["room"]) for m, x in cases]
        for k in METRICS:
            v = ([r["tail"]/max(r["voice_rms"], 1e-12) for r in rows] if k == "normalized"
                 else [r[k] for r in rows])
            np.testing.assert_allclose(stats[k]["mean"], np.mean(v), rtol=1e-10)
        assert stats["clipped"] == sum(r["clip"] for r in rows)
        p = read(tag + ".p232.json")
        assert [r["file"] for r in p] == [r["file"] for r in files]
        np.testing.assert_allclose(s["p232"][tag]["mean"], np.mean([r["si"] for r in p]))
        assert s["p232"][tag]["clipped"] == sum(r["clip"] for r in p)
        exported = tag in s["parity"] and graph(tag).exists()
        if tag in s["parity"]:
            check = read(tag + ".parity.json")
            assert check == s["parity"][tag]
            assert len(check["parity"]) == 24
            assert check["max_abs"] == max(d["peak"] for d in check["parity"]) < 1e-3
            assert check["max_rms"] == max(d["rms"] for d in check["parity"]) < 1e-5
            assert check["silence"] and check["reset"] and check["prefix_hops"] == [6, 11, 21]
            assert (check["hop"], check["delay"]) == (320, 704)
            assert exported or tag != s["selected"]
        if exported:
            for ext, h in s["finalists"][tag]["sha256"].items():
                assert sha(OUT / (tag + "." + ext)) == h
            onnx.checker.check_model(str(graph(tag)))
            run = Stream(graph(tag))
        if tag not in ("input", "vi"):
            assert len(s["timing"][tag]["rtf"]) == 32
        for i in ex["room"]:
            meta, xs = cases[i]
            k = f"room-{i:03d}"
            y = audio(k, tag, xs["room"])
            end = END + meta["p"]
            assert rms(y[end+4800:end+24000]) == rows[i]["tail"]
            if tag == "input":
                audio(k, "reference", xs["dry"])
            if exported:
                np.testing.assert_allclose(y, run(xs["room"]), rtol=1e-6, atol=1e-7)
        for name, (x, t) in dry.items():
            y = audio(name[:-4], tag, x)
            if tag == "input":
                audio(name[:-4], "reference", t)
            if exported:
                np.testing.assert_allclose(y, run(x), rtol=1e-6, atol=1e-7)
            assert bank.ev.si(y, t) == next(r["si"] for r in p if r["file"] == name)
        print(tag, "scores and audio OK")
    chosen = s["selected"]
    d = s["decision"][chosen]
    assert d["streaming"] and d["meets"] and d["clip"] == 0
    assert d["tail_ratio"] <= LIMITS["tail_ratio"] and d["voice"] >= LIMITS["voice"]
    assert d["p232"] >= LIMITS["p232"]
    print(chosen, "selected", d)
    print("ONNX SHA256", sha(graph(chosen)))


if __name__ == "__main__":
    verify()
