"""Package scored candidates, paired uncertainty, sources and listening examples."""

import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf
import torch
from common import a, config, home, hp, init, model, paths, read, sha, w, write
from fit import batch, jobs, length, seed
from rank import rank


def details(p):
    return {"sha256": sha(p), "bytes": p.stat().st_size}


def load(name):
    return list(map(json.loads, (a / "metrics" / f"{name}.jsonl").open()))


def paired(name, ref):
    x, y = load(name), load(ref)
    assert [(r["group"], r["file"]) for r in x] == [(r["group"], r["file"]) for r in y]
    rng = np.random.default_rng(seed)
    result = {}
    for g, k in [
        ("p232", "si"),
        ("mt", "dry"),
        ("clean_only", "err"),
        ("noise_only", "err"),
        ("pause_mix", "pause_rms"),
    ]:
        diff = np.array(
            [u[k] - v[k] for u, v in zip(x, y) if u.get("case", u["group"]) == g]
        )
        means = rng.choice(diff, size=(5000, len(diff))).mean(1)
        result[g] = {
            "n": len(diff),
            "metric": k,
            "delta": float(diff.mean()),
            "interval95": np.percentile(means, [2.5, 97.5]).tolist(),
            "wins": int(np.sum(diff > 0 if k in ("si", "dry") else diff < 0)),
        }
    return result


@torch.no_grad()
def audio(selected):
    examples = [("p232", "p232_001.wav"), ("mt", "valid_0000_snr-05.wav")] + [
        ("edges", min(paths["edges"][0].glob(f"*{case}.wav")).name)
        for case in ["noise_only", "clean_only", "pause_mix"]
    ]
    models = {s: model(s, a / f"{s}.pth").eval() for s in selected}
    for group, f in examples:
        x = read(paths[group][0] / f)
        signals = {"input": x, "reference": read(paths[group][1] / f)}
        for s, m in models.items():
            signals[s] = m(torch.from_numpy(x[None]))[0].numpy()[0]
        for key, sig in signals.items():
            sf.write(
                a / "audio" / f"{group}-{f[:-4]}-{key}.wav", sig, 48000, subtype="FLOAT"
            )


def deliver():
    candidates = sorted(w.glob("*.pth"))
    assert len(candidates) == 25, "Expected 5 baselines and 20 variants"
    experiments = {}
    for p in candidates:
        n = p.stem
        cpu = json.loads((a / "metrics" / f"{n}.cpu.json").read_text())
        assert len(cpu["parity"]) == 65 and cpu["ort_rss_delta_bytes"] > 0
        assert len(load(n)) == 1017
        experiments[n] = {"pth": details(p), "onnx": details(p.with_suffix(".onnx"))}
    chosen = rank()
    shutil.copyfile("PIPELINE-V3.md", a / "PIPELINE-V3.md")
    out = {}
    uncertainty = {}
    for size, r in chosen.items():
        name = r["name"]
        ref = size + ("-pub" if size == "small" else "-v2")
        uncertainty[name] = paired(name, ref)
        for ext in ["pth", "onnx"]:
            shutil.copyfile(w / f"{name}.{ext}", a / f"{size}.{ext}")
        fields = name.split("-")
        out[size] = {
            "candidate": name,
            "restored_v2_bn": name.endswith("-bn"),
            "reference": ref,
            "alpha": 0
            if len(fields) == 2
            else {"bn": 0.5, "half": 0.5, "q25": 0.25, "q75": 0.75}.get(fields[-1], 1),
            "epoch": int(fields[2]) if len(fields) > 2 else 0,
            "model_kwargs": json.loads(json.dumps(hp(size).model_kwargs, default=vars)),
            "metrics": r,
        }
    uncertainty["base-hybrid-1_vs_copy"] = paired("base-hybrid-1", "base-copy-1")
    write(a / "metrics/paired.json", uncertainty)
    audio(chosen)
    for folder in ["scripts", "configs"]:
        (a / folder).mkdir(exist_ok=True)
    for p in Path("scripts/v3").glob("*.*"):
        if p.suffix in (".sh", ".py"):
            shutil.copyfile(p, a / "scripts" / p.name)
    for p in [Path(config(size)) for size in chosen] + [
        Path("configs/fastenhancer_48khz/t_v2_finetune_early_lowlr.yaml")
    ]:
        shutil.copyfile(p, a / "configs" / p.name)
    for license in ("LICENSE-fastenhancer", "LICENSE-voice-isolator"):
        shutil.copyfile(home / "artifacts/student-v2" / license, a / license)
    sources = [
        init(s, t) for s in chosen for t in (["pub", "v2"] if s != "small" else ["pub"])
    ]
    vi = home / "repos/voice-isolator"
    sources.extend([vi / "models/denoiser_realtime.safetensors", w / "s.zip"])
    inventory = {}
    for p in list(a.glob("*")) + [
        p
        for sub in ["scripts", "configs", "metrics", "audio"]
        for p in (a / sub).glob("*")
    ]:
        if p.is_file() and p.name != "MANIFEST.json":
            inventory[str(p.relative_to(a))] = details(p)
    new = list(map(json.loads, (a / "new.jsonl").open()))
    audit = json.loads((a / "metrics/audit.json").read_text())
    assert len(new) == 8192 and not any(v["overlap_valid"] for v in audit.values())
    rev = lambda p: subprocess.check_output(
        ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
    ).strip()
    result = {
        "commit": rev("."),
        "branch": "astra/student-v3",
        "teacher_commit": rev(vi),
        "teacher": "denoiser_realtime streaming, fp16 with fp32 fallback, peak normalization",
        "teacher_precisions": Counter(r["precision"] for r in new),
        "train": {
            "index_inclusive": [[0, 7679], [8192, 16383]],
            "examples": 15872,
            "seed": seed,
            "generation_seed": 20251212,
            "case_seed_offset": 341,
            "mixer_block_seed_offset": 40200,
            "batch": batch,
            "crop": length,
            "lrs": jobs,
            "optimizer": "AdamW",
            "epochs": {"hybrid": [1, 3], "copy": [1]},
            "audit": audit,
        },
        "validation": "valid.jsonl",
        "models": out,
        "experiments": experiments,
        "inputs": {str(p): details(p) for p in sources},
        "sample_rate": 48000,
        "hop": 512,
        "fft": 1024,
        "alignment_delay_samples": 512,
        "streaming_pad": "constant zeros",
        "versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "onnxruntime": onnxruntime.__version__,
            "cuda": torch.version.cuda,
        },
        "ranking": {
            k: v
            for k, v in json.loads((a / "metrics/selection.json").read_text()).items()
            if k != "chosen"
        },
        "files": inventory,
    }
    write(a / "MANIFEST.json", result)
    for f, meta in inventory.items():
        assert details(a / f) == meta
    print("Verified", len(inventory), "files")


if __name__ == "__main__":
    deliver()
