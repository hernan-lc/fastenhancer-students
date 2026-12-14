"""Check hashes or validate the matched outputs. Run with python -m scripts.fase_a.verify."""
import json
import sys

import numpy as np
import soundfile as sf

from scripts.fase_a.audit import sha
from scripts.fase_a.data import OUT, FS, N, END, dev, rms
from scripts.fase_a.evaluate import SEED
from scripts.streaming import Stream


def load(name):
    return json.loads((OUT/name).read_text())


def validate(gate=False):
    result = load("summary.json")
    s = result["scores"]["rts"]
    assert result["effects"]["rts-v9"]["tail"]["ci"][1] < 0
    assert s["err"]["mean"] <= .022 and s["clean_db"]["median"] > -3 and s["low"] < 7
    print("RTS gate OK")
    if gate:
        return
    manifest = load("valid.json")
    assert len(manifest) == 140
    bank = list(dev(SEED, 140))
    assert [r for r, x in bank] == manifest
    for tag, metrics in result["scores"].items():
        scores = load(tag+".scores.json")
        assert len(scores) == len(manifest)
        assert all((r["room"], r["i"]) == (m["room"], i) for i, (r,m) in enumerate(zip(scores, manifest)))
        assert metrics["clipped"] == sum(r["clip"] for r in scores)
        for k in ("err", "gain", "noise", "tail", "pause"):
            np.testing.assert_allclose(np.mean([r[k] for r in scores]), metrics[k]["mean"])
        for i in (81, 94, 123):
            y, sr = sf.read(OUT/"audio"/f"{i:03d}-{tag}.wav", dtype="float32")
            assert sr == FS and y.shape == (N,)
            start = END+manifest[i]["p"]
            assert rms(y[start+4800:start+24000]) == scores[i]["tail"]
            if tag == "input":
                np.testing.assert_array_equal(bank[i][1]["room"], y)
                ref, _ = sf.read(OUT/"audio"/f"{i:03d}-reference.wav", dtype="float32")
                np.testing.assert_array_equal(bank[i][1]["dry"], ref)
    assert sum(load("inputs.json")["train"].values()) == 160000
    for tag in ("rts","dry","fir","fir-dry","cascade"):
        logs = list(map(json.loads, (OUT/(tag+".jsonl")).read_text().splitlines()))
        assert [r["step"] for r in logs] == [0,1,5,20,*range(50,10001,50)]
        assert all(np.isfinite(list(r.values())).all() for r in logs)
        p = load(tag+".parity.json")
        assert p["max_abs"] < 1e-3 and p["max_rms"] < 1e-5
        assert p["silence"] and p["reset"] and len(p["parity"]) == 24
        assert len(load("timing.json")[tag]["rtf"]) == 32
        stream = Stream(OUT/(tag+".onnx"))
        for i in (81, 94, 123):
            y, _ = sf.read(OUT/"audio"/f"{i:03d}-{tag}.wav", dtype="float32")
            np.testing.assert_allclose(stream(bank[i][1]["room"]), y, rtol=1e-6, atol=1e-7)
        print(tag, "OK")


if __name__ == "__main__":
    if "hashes" in sys.argv:
        files = load("MANIFEST.json")["files"]
        assert set(files) == {str(p.relative_to(OUT)) for p in OUT.rglob("*")
                              if p.is_file() and p != OUT/"MANIFEST.json"}
        for path, entry in files.items():
            assert sha(OUT/path) == entry["sha256"], path
        print(len(files), "sha256 OK")
    else:
        validate("gate" in sys.argv)
