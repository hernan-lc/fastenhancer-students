import json
import os
import sys
from pathlib import Path

import soundfile as sf
from common import paths, sha
from streaming import Stream
from v3.eval import score, summarize

root = Path(os.environ["V"])
metrics = root / "metrics"


def signals(row):
    file = row["file"]
    assert Path(file).name == file
    xs = []
    for folder in paths[row["group"]]:
        p = folder / file
        assert sha(p) == row["hashes"][str(folder)]
        x, sr = sf.read(p, dtype="float32")
        assert sr == 48000 and x.ndim == 1
        xs.append(x)
    assert len(set(map(len, xs))) == 1
    return xs


def dataset():
    rows = list(map(json.loads, (root / "valid.jsonl").open()))
    assert len(set((r["group"], r["file"]) for r in rows)) == len(rows) == 1017
    return sorted(rows, key=lambda r: ["edges", "mt", "p232", "teacher"].index(r["group"]))


def measure(name, count, part):
    files = [root / "work" / f"{name}.{i}.jsonl" for i in range(count)]
    rows = dataset()
    if part == -1:
        data = [json.loads(line) for f in files for line in f.read_text().splitlines()]
        key = lambda r: (r["group"], r["file"])
        assert sorted(map(key, data)) == sorted(map(key, rows))
        summarize(name, sorted(data, key=key), metrics)
        return
    run = Stream(root / (name + ".onnx"))
    with files[part].open("w", buffering=1) as out:
        for r in rows[part::count]:
            xs = signals(r)
            y = run(xs[0])
            result = score(r["group"], r["file"], xs, y)
            print(json.dumps(result, allow_nan=False), file=out)


if __name__ == "__main__":
    measure(sys.argv[1], *map(int, sys.argv[2:]))
