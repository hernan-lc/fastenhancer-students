"""Verify all case IDs, means, streaming checks, example files and run lengths."""

import json

import numpy as np
import soundfile as sf

from scripts.fase_a.data import END, FS, OUT, dev, rms
from scripts.iter_final.bank import SEED, ev, pairs
from scripts.iter_final.evaluate import examples, graph
from scripts.iter_final.results import read
from scripts.streaming import Stream


def audio(key, tag, x):
    y, sr = sf.read(OUT / "audio" / f"{key}-{tag}.wav", dtype="float32")
    assert sr == FS and y.shape == x.shape and np.isfinite(y).all()
    if tag == "input" or tag == "reference":
        np.testing.assert_array_equal(y, x)
    return y


def verify():
    s = read("summary.json")
    bank = list(dev(SEED, 140))
    assert len(bank) == 140 and [r for r, x in bank] == read("valid.json")
    files = read("p232.json")
    assert len(files) == 393 and all(f["file"].startswith("p232_") for f in files)
    ex = examples(bank, files)
    assert ex == read("examples.json")
    dry = {name: (x, t) for name, x, t in pairs() if name in ex["p232"]}
    assert len(dry) == 3
    log = list(map(json.loads, (OUT / "mixed.jsonl").read_text().splitlines()))
    assert [r["step"] for r in log] == [0, 1, 5, 20, *range(50, 10001, 50)]
    assert all(np.isfinite(list(r.values())).all() for r in log)
    assert sum(s["train"]["counts"].values()) == 160000
    assert s["train"]["verified_labels"] == 70000
    assert s["selected"] and s["decision"][s["selected"]]["meets"]
    for tag, stats in s["scores"].items():
        rows = read(tag + ".scores.json")
        assert [(r["i"], r["room"]) for r in rows] == [(m["i"], m["room"]) for m, x in bank]
        for k in ("tail", "dry", "voice", "err", "noise", "pause", "preserve", "gain", "clean_db"):
            np.testing.assert_allclose(stats[k]["mean"], np.mean([r[k] for r in rows]))
        assert stats["clipped"] == sum(r["clip"] for r in rows)
        p = read(tag + ".p232.json")
        assert [r["file"] for r in p] == [r["file"] for r in files]
        np.testing.assert_allclose(s["p232"][tag]["mean"], np.mean([r["si"] for r in p]))
        if tag in s["parity"]:
            check = read(tag + ".parity.json")
            assert check == s["parity"][tag]
            failures = [
                (r["i"], r["kind"])
                for r in check["parity"]
                if r["peak"] >= 1e-3 or r["rms"] >= 1e-5
            ]
            assert (not failures) == s["decision"][tag]["streaming"]
            if failures:
                print(tag, "FAIL parity", failures, "excluded from streaming selection")
                assert tag != s["selected"]
            if tag == s["selected"]:
                assert check["max_abs"] < 1e-3 and check["max_rms"] < 1e-5
            assert check["silence"] and check["reset"] and check["prefix_hops"] == [6, 11, 21]
            assert len(check["parity"]) == 24
            assert (check["hop"], check["delay"]) == (320, 704)
            run = Stream(graph(tag))
        if tag not in ("input", "vi"):
            assert len(s["timing"][tag]["rtf"]) == 32
        for i in ex["room"]:
            meta, xs = bank[i]
            k = f"room-{i:03d}"
            y = audio(k, tag, xs["room"])
            end = END + meta["p"]
            assert rms(y[end + 4800 : end + 24000]) == rows[i]["tail"]
            if tag == "input":
                audio(k, "reference", xs["dry"])
            if tag in s["parity"]:
                np.testing.assert_allclose(y, run(xs["room"]), rtol=1e-6, atol=1e-7)
        for name, (x, t) in dry.items():
            y = audio(name[:-4], tag, x)
            if tag == "input":
                audio(name[:-4], "reference", t)
            if tag in s["parity"]:
                np.testing.assert_allclose(y, run(x), rtol=1e-6, atol=1e-7)
            assert ev.si(y, t) == next(r["si"] for r in p if r["file"] == name)
        print(tag, "scores and audio OK")
    print(s["selected"], "selected, all streaming checks OK")


if __name__ == "__main__":
    verify()
