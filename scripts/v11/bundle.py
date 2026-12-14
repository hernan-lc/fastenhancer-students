"""Package only committed code and verify all inputs and outputs."""
import csv
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from common import sha, write
from measure import root


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def inventory():
    return {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p != root / "MANIFEST.json"}


assert git("branch", "--show-current") == "astra/student-v11"
assert not git("status", "--porcelain")
assert "OK" in (root / "tests.log").read_text().splitlines()
for rel, info in json.loads((root / "inherited.json").read_text())["files"].items():
    assert sha(root / rel) == info["sha256"], rel
for path in ("PIPELINE-V11.md", "scripts/v11/INFORME.md"):
    shutil.copy2(path, root / Path(path).name)
subprocess.run(["git", "archive", "-o", str(root / "source.tar.gz"), "HEAD"], check=True)
with (root/"metrics/summary.csv").open() as f:
    summary = {r["name"]: r for r in csv.DictReader(f)}
paired = json.loads((root/"metrics/paired.json").read_text())
models = {}
for name in sys.argv[1:]:
    assert sha(root / f"{name}.pth") == sha(root / f"work/{name}.pth")
    assert (root / f"{name}.onnx").is_file()
    refs = list((root / "audio").glob("ref-*.wav"))
    assert refs and all(f.with_name(name + f.name[3:]).is_file() for f in refs)
    cpu = json.loads((root / f"metrics/{name}.cpu.json").read_text())
    scores = json.loads((root / f"metrics/{name}.summary.json").read_text())
    assert scores["samples"] == 107976396 and scores["nonfinite"] == scores["silence_peak"] == 0
    assert cpu["reset"] and cpu["silence"] and len(cpu["parity"]) == 65
    assert (cpu["hop"], cpu["delay"]) == ((512, 512) if name.startswith("small-") else (320, 704))
    for ref in ("medium-context-head-128", "vi"):
        stats = paired[name+"__"+ref]
        assert stats["mt_dry"]["n"] == 72 and stats["p232_p5"]["n"] == 393
    if name.endswith("-fft64"):
        assert sha(root / f"{name}.pth") == sha(root / (name.removesuffix("-fft64")+".pth"))
    models[name] = dict(strict_parity=cpu["strict_parity"], over=scores["over"],
                        below_minus6=int(summary[name]["below6"]),
                        timing=f"metrics/{name}.timing.json", parity=f"metrics/{name}.cpu.json")
    assert (root/models[name]["timing"]).is_file()
    assert cpu["strict_parity"]
for source in ("alignment", "legacy"):
    for row in map(json.loads, (root/(source+".jsonl")).open()):
        assert sha(root/"targets"/row["file"]) == row["sha256"]
assert len(models) == 4
meta = dict(commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
            python=platform.python_version(), cuda=torch.version.cuda,
            versions={k: version(k) for k in ("torch", "onnx", "onnxruntime", "onnxsim",
                                              "numpy", "soundfile")},
            selection="dev/valid only", sample_rate=48000, seed=10103, models=models,
            files=inventory())
write(root / "MANIFEST.json", meta)
assert json.loads((root / "MANIFEST.json").read_text())["files"] == inventory()
print("Verified", len(meta["files"]), "files", sha(root / "MANIFEST.json"))
