import os
import json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

v = Path.home() / "artifacts/student-v3"
out = v.with_name(os.environ.get("STUDENT_V4_OUT", "student-v4"))
assert out.name == "student-v4" or out.name.startswith("student-v4-")
work = out / "work"
old = Path.home() / "datasets/v2/distill_mixtures_train"


def records():
    for name, ids, x, y in [
        ("old", range(7680), old / "train_noisy", old / "train_clean"),
        ("new", range(8192, 16384), v / "work/noisy", v / "work/teacher"),
    ]:
        for i, r in zip(
            ids, map(json.loads, (v / f"{name}.jsonl").open()), strict=True
        ):
            assert i == r["index"] and r["file"] == f"distill_{i:06}.wav"
            yield r, x / r["file"], y / r["file"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(row):
    r, x, y = row
    assert digest(x) == r["sha256"] and digest(y) == r["teacher_sha256"], x
    return r["case"]


if __name__ == "__main__":
    from collections import Counter

    with ThreadPoolExecutor(6) as pool:
        counts = Counter(pool.map(check, records()))
    print(counts)
    (out / "audit.json").write_text(
        json.dumps(
            dict(
                counts=counts,
                manifests={k: digest(v / k) for k in ("old.jsonl", "new.jsonl")},
            ),
            indent=2,
        )
    )
