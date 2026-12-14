"""Pin v11 inputs, retaining the original target store in place."""
import json
import os
import shutil
from pathlib import Path

from common import sha, write
from measure import root

prev = Path(os.environ["PREV"])
digest = sha(prev/"MANIFEST.json")
assert digest == "1724424c4d2a6fe4b0f1a090be989d04230e4a2065b01b3094bf8a5c35f29741"
files = json.loads((prev/"MANIFEST.json").read_text())["files"]
names = ["small", "medium-context-head-128", "vi", "small-direct-992", "medium-direct-992"]
items = ["LICENSE", "LICENSE-voice-isolator", "valid.jsonl"]
for name in names:
    suffixes = [".jsonl", ".summary.json", ".regions.csv", ".timing.json"]
    if name != "vi":
        suffixes.append(".cpu.json")
    items.extend("metrics/"+name+s for s in suffixes)
    items.extend(k for k in files if k.startswith("audio/"+name+"-") and
                 k.split(name+"-", 1)[1].startswith(("valid_", "p232_")))
items.extend(k for k in files if k.startswith(("audio/input-", "audio/ref-", "audio/dry-")))
external = ["alignment.jsonl", "legacy.jsonl", "train.jsonl", "metrics/training.json",
            "work/medium-direct.resume"]
for k in external + items:
    assert sha(prev/k) == files[k]["sha256"], k
for k in items:
    shutil.copy2(prev/k, root/k)
write(root/"inherited.json", dict(manifest=digest, source=str(prev),
                                  external={k: files[k] for k in external},
                                  files={k: files[k] for k in items}))
