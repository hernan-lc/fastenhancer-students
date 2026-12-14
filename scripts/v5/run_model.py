import os, json, sys, subprocess
from pairs import out as prev, digest, v
from common import paths, write
from v3 import bench, eval as ev
from v4.stream import session

assert prev.name == "student-v4"
out = prev.with_name(os.environ["STUDENT_V5_OUT"])
work = out / "work"
ev.w = bench.w = work
ev.a = bench.a = out
assert (
    digest(prev / "MANIFEST.json")
    == "1cb1a707ee5d642660a6d5034d842f5e3ebc75dcd44d2328a46fed75a4df77f3"
)
files = json.loads((prev / "MANIFEST.json").read_text())["files"]


def checked(rel):
    p = prev / rel
    assert digest(p) == files[rel]["sha256"], rel
    return p


def audit():
    rows = list(map(json.loads, checked("valid.jsonl").open()))
    assert len(rows) == 1017
    for r in rows:
        assert "/" not in r["file"]
        assert {str(d): digest(d / r["file"]) for d in paths[r["group"]]} == r["hashes"]
    for f, h in json.loads(checked("audit.json").read_text())["manifests"].items():
        assert f in ("old.jsonl", "new.jsonl") and digest(v / f) == h
    write(
        out / "audit.json",
        dict(
            valid=digest(prev / "valid.jsonl"),
            clips=len(rows),
            manifest=digest(prev / "MANIFEST.json"),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        audit()
    for name in sys.argv[2:]:
        if sys.argv[1] == "stream":
            assert not (out / "metrics" / (name + ".jsonl")).is_symlink()
            assert not (work / (name + ".onnx")).is_symlink()
            bench.bench(name, True, "student-v5")
            ev.evaluate(name, session(work / (name + ".onnx")))
        elif sys.argv[1] == "bench":
            bench.bench(name, False, "student-v5")
            p = out / "metrics" / f"{name}.cpu.json"
            s = json.loads(p.read_text())
            s["ort_rss_delta_bytes"] = int(
                subprocess.check_output(
                    [
                        sys.executable,
                        "scripts/v3/memory.py",
                        str(work / (name + ".onnx")),
                    ]
                )
            )
            write(p, s)
