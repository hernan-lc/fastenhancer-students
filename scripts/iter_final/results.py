"""Paired statistics, selection on dev, and loss/monitor curves."""

import itertools
import json
import sys

import numpy as np

from scripts.fase_a.data import OUT
from scripts.fase_a.stats import ci, compare
from scripts.iter_final.bank import SEED, write

BASE = ["input", "v9", "vi", "rts", "dry"]
LIMITS = {"tail_ratio": 1.5, "p232_gap": 0.4}


def read(name):
    return json.loads((OUT / name).read_text())


def curves(log):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), layout="constrained")
    for ax, (key, title) in zip(
        axes.flat,
        [
            ("loss", "Pérdida total · media por intervalo"),
            ("lr", "Tasa de aprendizaje"),
            ("tail", "Cola RMS · 32 salas, escala log"),
            ("p232", "SI-SDR · 32 archivos de p232 (dB)"),
        ],
    ):
        x, y = zip(*[(r["step"], r[key]) for r in log if key in r])
        ax.plot(x, y, color="#006b68", lw=1.6, marker="o" if len(y) < 30 else None, ms=3)
        if key == "tail":
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Paso")
    fig.savefig(OUT / "curvas.png", dpi=150)
    plt.close(fig)


def summary(candidates):
    names = BASE + candidates
    compare(names)
    out = read("summary.json")
    files = read("p232.json")
    ref = np.array([r["si"] for r in read("v9.p232.json")])
    idx = np.random.default_rng(SEED + 1).integers(
        len(files), size=(10000, len(files)), dtype=np.int32
    )
    p232 = out["p232"] = {}
    for name in names:
        rows = read(name + ".p232.json")
        assert [r["file"] for r in rows] == [f["file"] for f in files]
        val = np.array([r["si"] for r in rows])
        delta = val - ref
        p232[name] = {
            "n": len(rows),
            "mean": float(val.mean()),
            "median": float(np.median(val)),
            "p05": float(np.quantile(val, 0.05)),
            "diff": float(delta.mean()),
            "ci": ci(delta[idx].mean(1)),
            "wins": int((delta > 0).sum()),
            "clipped": sum(r["clip"] for r in rows),
            "peak": max(r["peak"] for r in rows),
        }
    out.update(
        seed=SEED,
        limits=LIMITS,
        timing=read("timing.json"),
        train=read("train.json"),
        parity={name: read(name + ".parity.json") for name in candidates},
    )
    out["decision"] = {}
    for tag in candidates:
        ratio = out["effects"][tag + "-rts"]["tail"]["ratio"]
        gap = -p232[tag]["diff"]
        p = out["parity"][tag]
        streaming = (
            p["max_abs"] < 1e-3
            and p["max_rms"] < 1e-5
            and p["reset"]
            and p["silence"]
            and p["prefix_hops"] == [6, 11, 21]
            and len(p["parity"]) == 24
        )
        out["decision"][tag] = {
            "tail_ratio": ratio,
            "p232_gap": gap,
            "streaming": streaming,
            "meets": ratio <= LIMITS["tail_ratio"] and gap <= LIMITS["p232_gap"],
        }
    eligible = [n for n, d in out["decision"].items() if d["streaming"] and d["meets"]]
    out["selected"] = max(eligible, key=lambda n: p232[n]["mean"], default=None)
    log = list(map(json.loads, (OUT / "mixed.jsonl").read_text().splitlines()))
    out["training_metrics"] = {
        "max_allocated_gb": max(r.get("GB", 0) for r in log),
        "retries": sum(r.get("retries", 0) for r in log),
        "update_seconds": sum(
            (b["step"] - a["step"]) * b["seconds"] for a, b in itertools.pairwise(log)
        ),
    }
    curves(log)
    write(OUT / "summary.json", out)
    print(p232, out["decision"])


if __name__ == "__main__":
    summary(sys.argv[1:])
