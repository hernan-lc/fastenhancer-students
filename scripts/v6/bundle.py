"""Archive the committed sources and verify every delivered file."""
import json
import platform
from pathlib import Path
import shutil
import subprocess
from importlib.metadata import version

import torch
from common import init, sha, state, write
from measure import root
from results import names, variants


def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()


def files():
    return {str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p != root / "MANIFEST.json"}


assert git("branch", "--show-current") == "astra/student-v6"
assert not git("status", "--porcelain")
assert "OK" in (root / "tests.log").read_text()
for size in ("medium", "large"):
    source = state(init(size, "pub"))
    selected = state(root / (size + ".pth"))
    assert source.keys() == selected.keys()
    assert all(torch.equal(source[k], selected[k]) for k in source)
for name in variants:
    for ext in ("pth", "onnx"):
        p = root / f"{name}.{ext}"
        target = root / "work" / p.name
        if p.exists():
            if target.exists():
                assert sha(target) == sha(p)
            p.replace(target)
        assert target.is_file()
for name in names + variants:
    examples = list((root / "audio").glob("ref-*.wav"))
    assert len(examples) == 5
    assert all(f.with_name(name + f.name[3:]).is_file() for f in examples)
shutil.copy2(root.parent / "student-v5/LICENSE-voice-isolator", root / "LICENSE-voice-isolator")
for path in ("PIPELINE-V6.md", "scripts/v6/INFORME.md", "LICENSE"):
    shutil.copy2(path, root / Path(path).name)
for path in ("scripts", "tests", "configs/fastenhancer_48khz"):
    shutil.copytree(path, root / path, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
subprocess.run(["git", "archive", "-o", str(root / "source.tar.gz"), "HEAD"], check=True)
meta = dict(commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
            python=platform.python_version(), cuda=torch.version.cuda,
            versions={k: version(k) for k in ("torch", "onnx", "onnxruntime", "onnxsim",
                                              "numpy", "soundfile")},
            selection="dev/valid only", sample_rate=48000, seed=6081,
            validated_variants={n: f"work/{n}" for n in variants},
            models={n: dict(source="student-v5" if n in names[:3] else "official 00500",
                            metrics=f"metrics/{n}.summary.json",
                            timing=f"metrics/{n}.timing.json",
                            parity=f"metrics/{n}.cpu.json") for n in names},
            files=files())
write(root / "MANIFEST.json", meta)
assert json.loads((root / "MANIFEST.json").read_text())["files"] == files()
print("Verified", len(meta["files"]), "files", sha(root / "MANIFEST.json"))
