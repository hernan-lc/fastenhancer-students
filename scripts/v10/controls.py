"""Pin dev evidence from v9 and check the cached streaming teacher audio."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
from common import sha, write
from measure import root, dataset, score, signals, metrics

nine = Path(os.environ["NINE"])
controls = ["small", "medium-blend-9-pad", "medium-spec-128", "medium-guard-64",
            "medium-context-head-128"]
cache = nine.parent / "student-v6/work/vi"


def inherit():
    manifest = nine / "MANIFEST.json"
    assert sha(manifest) == "cae543a4d739dbb7af682942c52d6025efb1021fefa627d1492b78d3a161bdae"
    files = json.loads(manifest.read_text())["files"]
    items = ["LICENSE", "LICENSE-voice-isolator", "valid.jsonl"]
    for name in controls + ["vi"]:
        items.extend("metrics/" + name + ext for ext in (".jsonl", ".summary.json"))
        if name != "vi":
            items.extend(["metrics/" + name + ".cpu.json", name + ".onnx"])
    for item in items:
        assert sha(nine / item) == files[item]["sha256"]
        shutil.copy2(nine / item, root / item)
    assert sha(nine / "medium-speech-v9.onnx") == sha(root / (controls[-1]+".onnx"))
    original = {(r["group"], r["file"]): r for r in map(json.loads, (metrics/"vi.jsonl").open())}
    assert len(original) == 505
    hashes = {}
    for row in dataset():
        g, f = row["group"], row["file"]
        if g == "teacher":
            continue
        xs = signals(row)
        path = cache / (g+f+".npy")
        y = np.load(path)
        assert y.shape == xs[0].shape
        assert score(g, f, xs, y) == original[g, f], f
        hashes[path.name] = sha(path)
    write(root/"inherited.json", dict(manifest=sha(manifest), files={k: files[k] for k in items},
                                      teacher_cache=hashes))


if __name__ == "__main__":
    inherit()
