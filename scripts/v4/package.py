"""Bundle the dev shortlist, checksums and aligned listening material."""

import json, shutil, subprocess, sys, platform
from pathlib import Path
import soundfile as sf
import numpy as np
import torch, onnxruntime, onnx
from common import paths, read, config, write
from pairs import out, work, v, digest
from stream import session


def audio(models):
    examples = [("p232", "p232_001.wav"), ("mt", "valid_0000_snr-05.wav")] + [
        ("edges", min(paths["edges"][0].glob(f"*{case}.wav")).name)
        for case in ("clean_only", "noise_only", "pause_mix")
    ]
    engines = {name: session(work / (name + ".onnx")) for name in models}
    for group, f in examples:
        x, ref = [read(p / f) for p in paths[group][:2]]
        folder = out / "audio" / Path(f).stem
        folder.mkdir(exist_ok=True)
        for tag, y in {
            "input": x,
            "reference": ref,
            **{n: run(x) for n, run in engines.items()},
        }.items():
            assert np.isfinite(y).all() and y.shape == ref.shape
            sf.write(folder / (tag + ".wav"), y, 48000, subtype="FLOAT")


def package(names):
    assert len(names) == 3
    models = {}
    inputs = []
    listen = []
    for size, name in zip(("tiny", "base", "small"), names):
        assert name.startswith(size + "-")
        root = out / "metrics"
        s = json.loads((root / (name + ".summary.json")).read_text())
        cpu = json.loads((root / (name + ".cpu.json")).read_text())
        parity = cpu.pop("parity")
        cpu.pop("rtfs")
        cpu["max_abs"] = max(r["max_abs"] for r in parity.values())
        assert len(parity) == 65 and cpu["max_abs"] < 1e-4 and cpu["xrt"] > 3
        assert (
            cpu["ort_rss_delta_bytes"] > 0
            and s["silence_peak"] == 0
            and s["peak"] < 1.25
        )
        assert max(r["peak"] for f, r in parity.items() if "silence" in f) == 0
        models[size] = dict(candidate=name, metrics=s, cpu=cpu)
        listen.extend(
            [name, size + "-v3", size + ("-pub" if size == "small" else "-v2")]
        )
        for ext in ("pth", "onnx"):
            shutil.copyfile(work / f"{name}.{ext}", out / f"{size}.{ext}")
            inputs.append(v / f"{size}.{ext}")
        onnx.checker.check_model(str(out / f"{size}.onnx"))
        inputs.extend(
            [
                v / "work" / (size + "-" + tag + ".pth")
                for tag in (["pub"] if size == "small" else ["pub", "v2"])
            ]
        )
        inputs.append(
            v / "work" / (size + "-hybrid-" + ("1" if size == "tiny" else "3") + ".pth")
        )
        inputs.append(
            v / "work" / (size + ("-pub" if size == "small" else "-v2") + ".onnx")
        )
    audio(set(listen))
    for file in ("LICENSE-fastenhancer", "LICENSE-voice-isolator"):
        shutil.copyfile(v / file, out / file)
    files = (
        [Path(config(s)) for s in models]
        + list(Path("scripts/v4").glob("*.py"))
        + [Path("scripts/v4/run.sh")]
    )
    files.extend(
        Path("scripts/v3") / (f + ".py") for f in ("common", "eval", "bench", "memory")
    )
    files.extend(
        Path("scripts") / (f + ".py") for f in ("evaluate_pairs", "export_onnx")
    )
    for p in files:
        (out / p.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, out / p)
    shutil.copyfile("PIPELINE-V4.md", out / "PIPELINE-V4.md")
    shutil.copyfile("scripts/v4/INFORME.md", out / "INFORME.md")

    def details(p):
        return dict(bytes=p.stat().st_size, sha256=digest(p))

    inventory = {
        str(p.relative_to(out)): details(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "MANIFEST.json" and p.suffix != ".log"
    }
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    write(
        out / "MANIFEST.json",
        dict(
            models=models,
            branch=git("branch", "--show-current"),
            commit=git("rev-parse", "HEAD"),
            train=json.loads((out / "audit.json").read_text()),
            validation="valid.jsonl",
            sample_rate=48000,
            hop=512,
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            ort=onnxruntime.__version__,
            onnx=onnx.__version__,
            cpu=next(
                s.split(":")[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            gpu=torch.cuda.get_device_name(),
            inputs={str(p): details(p) for p in inputs},
            files=inventory,
        ),
    )
    assert all(digest(out / k) == r["sha256"] for k, r in inventory.items())


if __name__ == "__main__":
    package(sys.argv[1:])
