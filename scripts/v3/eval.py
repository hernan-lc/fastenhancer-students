"""Full dev suites, streaming-compatible zero boundary conditions."""

import json
import sys
from functools import lru_cache

import numpy as np
import torch
from common import a, model, paths, read, w, write
from evaluate_pairs import si_sdr
from stream_reference import aligned

edges = ["clean_only", "noise_only", "silence", "pause_mix"]


@lru_cache(None)
def data(group, hop=512):
    dirs = paths[group]
    files = sorted(dirs[0].glob("p232_*.wav" if group == "p232" else "*.wav"))
    assert len(files) == {"p232": 393, "teacher": 512, "mt": 76, "edges": 40}[group]
    rows = []
    for p in files:
        if group == "mt" and any(k in p.name for k in edges):
            continue
        xs = [read(folder / p.name, hop) for folder in dirs]
        assert len(set(map(len, xs))) == 1
        rows.append((p.name, xs))
    return sorted(rows, key=lambda r: len(r[1][0]))


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


@torch.no_grad()
def evaluate(name, stream=None):
    size = name.split("-")[0]
    if stream is None:
        m = model(size, w / (name + ".pth")).eval().cuda()
    rows = []
    for group in paths:
        hop = m.stft.hop_size if stream is None else getattr(stream, "hop", 512)
        dataset = data(group) if hop == 512 else data(group, hop)
        for i in range(0, len(dataset), 4):
            batch = dataset[i : i + 4]
            if stream is not None:
                ys = [stream(signals[0]) for _, signals in batch]
            else:
                x = np.zeros((len(batch), len(batch[-1][1][0])), np.float32)
                for j, (_, signals) in enumerate(batch):
                    x[j, : len(signals[0])] = signals[0]
                ys = aligned(m, torch.from_numpy(x).cuda()).cpu().numpy()
            assert all(np.isfinite(y).all() for y in ys)
            for (file, (inp, ref, *other)), y in zip(batch, ys):
                rows.append(score(group, file, (inp, ref, *other), y))
    summarize(name, rows, a / "metrics")


def score(group, file, signals, y):
    inp, ref, *other = signals
    y = y[: len(ref)]
    r = {
        "group": group,
        "file": file,
        "err": rms(y - ref),
        "peak": float(abs(y).max()),
        "err_peak": float(abs(y - ref).max()),
        "out_rms": rms(y),
        "ref_rms": rms(ref),
        "over": int((abs(y) >= 1).sum()),
        "samples": len(y),
    }
    if group == "edges":
        r["case"] = next(k for k in edges if k in file)
        if r["case"] == "pause_mix":
            z = y[ref == 0]
            r.update(pause_rms=rms(z), pause_peak=float(abs(z).max()))
    elif group != "teacher" or rms(ref) > 0.001:
        for key, signal in zip(("si", "early", "dry"), [ref, *other]):
            r[key] = float(si_sdr(y, signal))
            r[key + "_gain"] = r[key] - float(si_sdr(inp, signal))
    return r


def summarize(name, rows, root):
    size = name.split("-")[0]
    (root / (name + ".jsonl")).write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    s = {
        "name": name,
        "over": sum(r["over"] for r in rows),
        "peak": max(r["peak"] for r in rows),
        "samples": sum(r["samples"] for r in rows),
        "nonfinite": 0,
    }
    for g in paths:
        sub = [r for r in rows if r["group"] == g]
        for k in ["si", "si_gain", "early", "early_gain", "dry", "dry_gain", "err"]:
            vals = [r[k] for r in sub if k in r]
            if vals:
                s[g + "_" + k] = float(np.mean(vals))
                s[g + "_" + k + "_n"] = len(vals)
        if g == "p232" and sub:
            for key in ["si", "si_gain"]:
                for q in [1, 5, 10, 50]:
                    s[f"{key}_p{q}"] = float(np.percentile([r[key] for r in sub], q))
            for tag in ["pub", "v2"] if size != "small" else ["pub"]:
                baseline = root / f"{size}-{tag}.jsonl"
                if not baseline.exists():
                    continue
                b = {
                    r["file"]: r["si"]
                    for r in map(json.loads, baseline.open())
                    if r["group"] == g
                }
                diff = np.array([r["si"] - b[r["file"]] for r in sub])
                s[tag + "_wins"] = int((diff > 0).sum())
                s[tag + "_delta"] = float(diff.mean())
                s[tag + "_p05"] = float(np.percentile(diff, 5))
    for case in edges:
        sub = [r for r in rows if r.get("case") == case]
        for key in ["err", "out_rms", "peak", "err_peak", "pause_rms", "pause_peak"]:
            if key in sub[0]:
                s[case + "_" + key] = float(
                    (max if "peak" in key else np.mean)([r[key] for r in sub])
                )
    write(root / (name + ".summary.json"), s)
    print(
        name,
        *[
            round(s[k], 5)
            for k in (
                "p232_si",
                "mt_si",
                "mt_early",
                "mt_dry",
                "clean_only_err",
                "noise_only_err",
                "pause_mix_pause_rms",
                "teacher_si",
                "peak",
                "over",
            )
            if k in s
        ],
        flush=True,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        evaluate(name)
