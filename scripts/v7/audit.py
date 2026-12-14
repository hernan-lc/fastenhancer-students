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
    for name, count in (("train.jsonl", 5120), ("edge-train.jsonl", 1536)):
        rows = read(name)
        assert len(rows) == len({r["file"] for r in rows}) == count
        for r in rows:
            assert r["file"] not in samples
            assert r["index"] < 7680 or 8192 <= r["index"] < 16384
            assert r["sha256"] not in hashes, r["file"]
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
        assert info["strict_parity"] and info["hop"] + info["delay"] == 1024
        for ref in ("small", "medium", "medium-div2", "vi"):
            contrast = paired[f"{name}__{ref}"]
            assert contrast["p232_si"]["n"] == 393 and contrast["mt_dry"]["n"] == 72
            assert ("teacher_si" in contrast) == (ref != "vi")
        if name.endswith("-pad"):
            assert not any(r["over"] for r in rows), name


def verify():
    meta = json.loads((root / "MANIFEST.json").read_text())
    for name, record in meta["files"].items():
        path = root / name
        assert path.stat().st_size == record["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], name
    check_outputs([n for n, r in meta["models"].items() if r["source"] == "v7"])
    print("Verified", len(meta["files"]), "files and dev evidence")


if __name__ == "__main__":
    verify()
