"""Check for exact non-silent input reuse at PCM16 resolution."""

import hashlib
import json
from collections import Counter

import numpy as np
import soundfile as sf
from common import a, old, paths, w, write


def fingerprint(p):
    x, s = sf.read(p, dtype="float32")
    assert s == 48000 and np.isfinite(x).all()
    samples = np.clip(np.floor(x * 32768), -32768, 32767).astype("<i2")
    return hashlib.sha256(samples.tobytes()).hexdigest() if np.any(samples) else None


seen = set()
for group, folders in paths.items():
    for p in folders[0].glob("p232_*.wav" if group == "p232" else "*.wav"):
        digest = fingerprint(p)
        if digest:
            seen.add(digest)
stats = {}
prior = set()
for key in ["old", "new"]:
    rows = (
        list(map(json.loads, (a / (key + ".jsonl")).open()))
        if key == "old"
        else [
            r
            for i in range(8192, 16384, 32)
            for r in map(json.loads, (w / f"{i}.jsonl").open())
        ]
    )
    local = set()
    dup = []
    overlap = []
    for r in rows:
        f = r["file"]
        path = (old / "train_noisy" if key == "old" else w / "noisy") / f
        digest = fingerprint(path)
        if digest is None:
            assert r["case"] == "silence", f
            continue
        if digest in seen:
            overlap.append(f)
        if digest in prior or digest in local:
            dup.append(f)
        local.add(digest)
    prior.update(local)
    stats[key] = {
        "cases": Counter(r["case"] for r in rows),
        "reverb": sum(r["reverb"] for r in rows),
        "duplicate_train": dup,
        "overlap_valid": overlap,
        "unique_active": len(local),
        "max_replay_error": max(r.get("replay_max_abs", 0) for r in rows),
    }
    print(key, stats[key])
write(a / "metrics/audit.json", stats)
assert not any(s["overlap_valid"] for s in stats.values())
