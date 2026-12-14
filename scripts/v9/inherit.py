"""Import only the pinned dev controls and their matching evidence."""
import json
import shutil
from pathlib import Path

from common import sha, write
from measure import root

source = Path.home() / "artifacts/student-v8"
manifest = source / "MANIFEST.json"
assert sha(manifest) == "d04f8fa50f1bf06381eb001d0400c28069c990939559a9215cae01701ce0f692"
files = json.loads(manifest.read_text())["files"]
controls = ["tiny", "base", "small", "medium", "medium-div2", "large", "medium-blend-9-pad", "medium-spec-128", "medium-guard-64"]
items = ["valid.jsonl", "LICENSE", "LICENSE-voice-isolator", "inputs.json", "medium-balanced-v8.pth", "medium-balanced-v8.onnx"]
for name in controls + ["vi"]:
    if name != "vi":
        items.extend(name + ext for ext in (".pth", ".onnx"))
    for ext in (".jsonl", ".summary.json", ".cpu.json", ".timing.json"):
        if name != "vi" or ext in (".jsonl", ".summary.json"):
            items.append("metrics/" + name + ext)
for tag in controls + ["input", "ref", "vi"]:
    for suffix in ("p232_001", "valid_0000_snr-05", "valid_0000_clean_only",
                   "valid_0002_pause_mix", "valid_0004_noise_only"):
        items.append(f"audio/{tag}-{suffix}.wav")
for item in items:
    p = source / item
    assert sha(p) == files[item]["sha256"], item
    q = root / item.removeprefix("work/")
    if q.exists():
        assert sha(q) == sha(p)
    else:
        shutil.copy2(p, q)
write(root / "inherited.json", dict(manifest=sha(manifest), files={k: files[k] for k in items}))
