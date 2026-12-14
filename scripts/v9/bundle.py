"""Package only committed code and verify all inputs and outputs."""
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
from results import names


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def inventory():
    return {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p != root / "MANIFEST.json"}


assert git("branch", "--show-current") == "astra/student-v9"
assert not git("status", "--porcelain")
assert "OK" in (root / "tests.log").read_text().splitlines()
for rel, info in json.loads((root / "inherited.json").read_text())["files"].items():
    assert sha(root / rel.removeprefix("work/")) == info["sha256"], rel
for path in ("PIPELINE-V9.md", "scripts/v9/INFORME.md"):
    shutil.copy2(path, root / Path(path).name)
for path in ("scripts", "tests", "configs/fastenhancer_48khz"):
    shutil.copytree(path, root / path, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
subprocess.run(["git", "archive", "-o", str(root / "source.tar.gz"), "HEAD"], check=True)
technical = json.loads((root / "metrics/technical.json").read_text())
models = {}
for name in names + ["medium-div2", "medium-blend-9-pad", "medium-spec-128", "medium-guard-64", *sys.argv[1:]]:
    for ext in ("pth", "onnx"):
        assert (root / f"{name}.{ext}").is_file()
    refs = list((root / "audio").glob("ref-*.wav"))
    assert len(refs) == 5 and all(f.with_name(name + f.name[3:]).is_file() for f in refs)
    if name in sys.argv[1:]:
        assert sha(root / f"{name}.pth") == sha(root / f"work/{name}.pth")
    models[name] = dict(technical=technical[name], source="v9" if name in sys.argv[1:] else "student-v8",
                        metrics=f"metrics/{name}.summary.json",
                        timing=f"metrics/{name}.timing.json", parity=f"metrics/{name}.cpu.json")
candidate = "medium-context-head-128"
alias = "medium-speech-v9"
assert technical[candidate]["eligible"]
for ext in ("pth", "onnx"):
    source = root / f"{candidate}.{ext}"
    destination = root / f"{alias}.{ext}"
    shutil.copy2(source, destination)
    assert sha(source) == sha(destination)
assert sha(root / "medium-public-v9-run.onnx") == sha(root / "medium.onnx")
meta = dict(commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
            python=platform.python_version(), cuda=torch.version.cuda,
            versions={k: version(k) for k in ("torch", "onnx", "onnxruntime", "onnxsim",
                                              "numpy", "soundfile")},
            selection="dev/valid only", sample_rate=48000, seed=9103, models=models,
            recommended_medium=candidate, aliases={alias: candidate, "medium-balanced-v8": "medium-guard-64"},
            baseline_medium="medium-guard-64", files=inventory())
write(root / "MANIFEST.json", meta)
assert json.loads((root / "MANIFEST.json").read_text())["files"] == inventory()
print("Verified", len(meta["files"]), "files", sha(root / "MANIFEST.json"))
