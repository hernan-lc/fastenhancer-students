"""Reuse only verified dev reference data and single-thread timing."""
import json
from shutil import copyfile
from common import sha
from measure import root
from scripts.v10.controls import controls

ten = root.parent/"student-v10"
manifest = ten/"MANIFEST.json"
assert sha(manifest) == "848f7b5a03666a50cb7e718dfa46b5e433f983dd66fddc73b373e872a7cf2df5"
files = json.loads(manifest.read_text())["files"]
assert sha(root/"valid.jsonl") == files["valid.jsonl"]["sha256"]
for name in [*controls, "vi", "medium-t50-992-fft64"]:
    for ext in ("regions.csv", "timing.json", "cpu.json", "jsonl", "summary.json"):
        if name == "vi" and ext == "cpu.json":
            continue
        rel = f"metrics/{name}.{ext}"
        if ext == "timing.json" or not (root/rel).exists():
            copyfile(ten/rel, root/rel)
        assert sha(root/rel) == files[rel]["sha256"]
