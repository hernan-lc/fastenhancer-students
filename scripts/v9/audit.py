"""Check split isolation, clip coverage, and per-model integrity before packaging."""
import hashlib
import json
import math
import os
from pathlib import Path

root = Path(os.environ["V"])


def read(name):
    return [json.loads(line) for line in (root / name).read_text().splitlines()]


def check_inputs():
    valid = read("valid.jsonl")
    samples = {r["file"] for r in valid}
    hashes = {digest for r in valid for digest in r["hashes"].values()}
    assert len(samples) == 1017
    rows = read("train.jsonl")
    assert len(rows) == len({r["file"] for r in rows}) == 15872
    collisions = []
    for r in rows:
        assert r["file"] not in samples
        assert 0 <= r["index"] < 7680 or 8192 <= r["index"] < 16384
        if r["sha256"] in hashes:
            assert r["case"] == "silence"
            collisions.append(r)
    assert len(collisions) == 199
    pool = {r["index"]: r for r in rows}
    peaks = read("peaks.jsonl")
    assert len(peaks) == len({r["index"] for r in peaks}) == 192 * 16
    assert all(r == dict(pool[r["index"]], start=r["start"]) for r in peaks)
    rows += peaks
    assert all(0 <= r["start"] <= 47744 for r in rows)
    for r in rows:
        if r["case"] == "pause_mix":
            assert r["start"] <= r["pause"][0] < r["pause"][1] <= r["start"] + 48000
    return {(r["group"], r["file"]) for r in valid}


def check_outputs(names):
    expected = check_inputs()
    paired = json.loads((root / "metrics/paired.json").read_text())
    for name in names:
        rows = read(f"metrics/{name}.jsonl")
        assert len(rows) == len(expected) and {(r["group"], r["file"]) for r in rows} == expected
        assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
        assert all(r["peak"] == 0 for r in rows if r.get("case") == "silence")
        info = json.loads((root / f"metrics/{name}.cpu.json").read_text())
        assert info["reset"] and info["silence"] and info["prefix_hops"] == [6, 11, 21]
        assert (info["hop"], info["delay"]) == (320, 704)
        parity = list(info["parity"].values())
        assert len(parity) == 65
        passed = all(r["max_abs"] < 1e-3 and r["rms"] < 1e-5 for r in parity)
        assert info["strict_parity"] == passed
        status = json.loads((root / "metrics/technical.json").read_text())[name]
        assert status["strict_parity"] == passed
        assert status["clipped_samples"] == sum(r["over"] for r in rows)
        assert status["eligible"] == (passed and not status["clipped_samples"])
        for ref in ("small", "medium", "medium-div2", "medium-blend-9-pad", "medium-spec-128", "medium-guard-64", "vi"):
            contrast = paired[f"{name}__{ref}"]
            assert contrast["p232_si"]["n"] == 393 and contrast["mt_dry"]["n"] == 72
            assert ("teacher_si" in contrast) == (ref != "vi")



def verify():
    meta = json.loads((root / "MANIFEST.json").read_text())
    for name, record in meta["files"].items():
        path = root / name
        assert path.stat().st_size == record["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], name
    recommended = meta["recommended_medium"]
    assert meta["models"][recommended]["technical"]["eligible"]
    for alias, model in meta["aliases"].items():
        for ext in ("pth", "onnx"):
            assert meta["files"][f"{alias}.{ext}"] == meta["files"][f"{model}.{ext}"]
    check_outputs([n for n, r in meta["models"].items() if r["source"] == "v9"])
    print("Verified", len(meta["files"]), "files and dev evidence")


if __name__ == "__main__":
    verify()
