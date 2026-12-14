"""Assemble selected artifacts and verify every file, including linked baselines."""

import json, shutil, subprocess, sys
from pathlib import Path
import torch, numpy, onnxruntime, onnx
from common import config, write
from run_model import out, work, checked, digest, prev
from verify import controls
from v4 import package


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def build(names):
    checks = json.loads((out / "metrics/checks.json").read_text())
    assert len(checks) == 4 and len(names) == len(set(names))
    models = {}
    listen = []
    for size, control in controls.items():
        name = next((x for x in names if x.startswith(size + "-")), control)
        replace = name != control
        if replace:
            assert name in checks
            for ext in ("pth", "onnx"):
                src = work / (name + "." + ext)
                dst = out / (size + "." + ext)
                shutil.copyfile(src, dst)
                assert digest(src) == digest(dst)
            listen.append(name)
        models[size] = dict(
            candidate=name,
            replace=replace,
            location=str(out if replace else prev),
            metrics=json.loads(
                (out / "metrics" / (name + ".summary.json")).read_text()
            ),
        )
        listen.append(control)
        for suffix in ("pth", "onnx"):
            src = checked(size + "." + suffix)
            dst = work / (control + "." + suffix)
            if not dst.exists():
                dst.symlink_to(src)
            assert dst.resolve() == src
    package.out, package.work = out, work
    package.audio(listen)
    for f in ["LICENSE-fastenhancer", "LICENSE-voice-isolator", "valid.jsonl"]:
        if not (out / f).exists():
            (out / f).symlink_to(checked(f))
    files = [Path("PIPELINE-V5.md")] + [Path(config(s)) for s in controls]
    files.extend(Path("scripts/v5").glob("*.py"))
    files.extend(Path("scripts/v5").glob("*.sh"))
    files.extend(
        Path("scripts") / (x + ".py")
        for x in (
            "v3/common",
            "v3/bench",
            "v3/eval",
            "v3/memory",
            "v4/pairs",
            "v4/package",
            "v4/stats",
            "v4/stream",
            "export_onnx",
            "evaluate_pairs",
        )
    )
    for p in files:
        (out / p.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, out / p)
    shutil.copyfile("scripts/v5/INFORME.md", out / "INFORME.md")
    items = {
        str(p.relative_to(out)): dict(
            bytes=p.stat().st_size,
            sha256=digest(p),
            link=str(p.resolve()) if p.is_symlink() else None,
        )
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "MANIFEST.json"
    }
    write(
        out / "MANIFEST.json",
        dict(
            models=models,
            branch=git("branch", "--show-current"),
            commit=git("rev-parse", "HEAD"),
            sample_rate=48000,
            hop=512,
            versions=dict(
                python=sys.version,
                torch=torch.__version__,
                numpy=numpy.__version__,
                ort=onnxruntime.__version__,
                onnx=onnx.__version__,
            ),
            previous=str(prev / "MANIFEST.json"),
            inputs=json.loads((out / "audit.json").read_text()),
            files=items,
        ),
    )
    for f, row in json.loads((out / "MANIFEST.json").read_text())["files"].items():
        assert digest(out / f) == row["sha256"], f
    print(len(items), "SHA-256 OK", digest(out / "MANIFEST.json"))


if __name__ == "__main__":
    build(sys.argv[1:])
