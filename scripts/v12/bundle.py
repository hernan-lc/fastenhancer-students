"""Verify complete dev runs, input provenance and the v12 storage bound."""
import csv
import json
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from common import init, sha, write
from measure import root, metrics


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def inventory():
    return {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p != root/"MANIFEST.json"}


assert git("branch", "--show-current") == "astra/student-v12"
assert not git("status", "--porcelain")
assert "OK" in (root/"tests.log").read_text().splitlines()
inputs = json.loads((root/"inherited.json").read_text())
prev = Path(inputs["source"])
assert inputs["manifest"] == sha(prev/"MANIFEST.json")
for group, directory in [("files", root), ("external", prev)]:
    for rel, info in inputs[group].items():
        assert sha(directory/rel) == info["sha256"], rel
assert not (root/"targets").exists()
for path in ("PIPELINE-V12.md", "scripts/v12/INFORME.md"):
    shutil.copy2(path, root/Path(path).name)
subprocess.run(["git", "archive", "-o", str(root/"source.tar.gz"), "HEAD"], check=True)
with (metrics/"summary.csv").open() as f:
    summary = {r["name"]: r for r in csv.DictReader(f)}
paired = json.loads((metrics/"paired.json").read_text())
models = {}
for name in ("large", "large-direct-992", "medium-direct-1984"):
    if name == "medium-direct-1984" and name not in summary:
        continue
    if name != "large":
        assert sha(root/f"{name}.pth") == sha(root/f"work/{name}.pth")
    assert (root/f"{name}.onnx").is_file()
    refs = list((root/"audio").glob("ref-*.wav"))
    assert refs and all(f.with_name(name+f.name[3:]).is_file() for f in refs)
    cpu = json.loads((metrics/f"{name}.cpu.json").read_text())
    scores = json.loads((metrics/f"{name}.summary.json").read_text())
    assert scores["samples"] == 107976396 and scores["nonfinite"] == scores["silence_peak"] == 0
    assert cpu["reset"] and cpu["silence"] and len(cpu["parity"]) == 65 and cpu["strict_parity"]
    assert (cpu["hop"], cpu["delay"]) == ((200, 824) if name.startswith("large") else (320, 704))
    for ref in ("medium-context-head-128", "vi"):
        stats = paired[name+"__"+ref]
        assert stats["mt_dry"]["n"] == 72 and stats["p232_p5"]["n"] == 393
    models[name] = dict(strict_parity=True, over=scores["over"], below_minus6=int(summary[name]["below6"]),
                        timing=f"metrics/{name}.timing.json", parity=f"metrics/{name}.cpu.json")
    assert (root/models[name]["timing"]).is_file()
initial = init("large", "pub")
meta = dict(commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
            python=platform.python_version(), cuda=torch.version.cuda,
            versions={k: version(k) for k in ("torch", "onnx", "onnxruntime", "onnxsim",
                                              "numpy", "soundfile")},
            selection="dev/valid only", sample_rate=48000, seed=10103, models=models,
            initial={str(initial): sha(initial)}, targets=str(prev/"targets"), files=inventory())
write(root/"MANIFEST.json", meta)
assert json.loads((root/"MANIFEST.json").read_text())["files"] == inventory()
assert sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) < 2_000_000_000
print("Verified", len(meta["files"]), "files", sha(root/"MANIFEST.json"))
