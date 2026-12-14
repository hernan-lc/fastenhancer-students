"""Separate diagnostics during training from complete development comparisons."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.iter2.results import OUT, read

TEAL = "#006d70"
ORANGE = "#b5531b"
GRAY = "#435367"


def style(axes):
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)


def curves(s):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), layout="constrained")
    style(axes)
    for name, color in [("ajuste", ORANGE), ("recorrido", TEAL)]:
        rows = list(map(json.loads, (OUT / f"{name}.jsonl").read_text().splitlines()))
        items = [("loss", "Pérdida media"), ("protect", "Preservación ponderada"),
                 ("lr", "Tasa de aprendizaje"), ("tail", "Cola RMS"),
                 ("voice", "Nivel de voz en sala (dB)"), ("p232", "SI-SDR en p232 (dB)")]
        for ax, (key, title) in zip(axes.flat, items):
            x, y = zip(*[(r["step"], r[key]) for r in rows if key in r])
            ax.plot(np.asarray(x)*100/rows[-1]["step"], y,
                    label=f"{name} · {rows[-1]['step']} pasos", lw=1.55,
                    marker="o" if len(x) < 30 else None, ms=4, color=color)
            if key == "tail":
                ax.set_yscale("log")
            ax.set_title(title, loc="left")
            ax.set_xlabel("Avance del recorrido (%)")
    axes[0, 0].legend(fontsize=9, frameon=False)
    fig.suptitle("Entrenamiento  /  Diagnósticos en 32 salas y 32 archivos de p232",
                 x=.02, ha="left", fontsize=15)
    fig.savefig(OUT / "curvas.png", dpi=160)
    plt.close(fig)


def frontier(s):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    style(axes)
    screen = s["screening"]
    names = ["mix90"] + [k for k in screen if k != "mix90"]
    for ax, key, title in zip(axes, ("tail", "p232"), ("Cola / mix90", "SI-SDR p232 (dB)")):
        ax.axvline(-1.5, color=GRAY, ls="--", lw=1)
        ax.axhline(1.5 if key == "tail" else 19.8, color=GRAY, ls="--", lw=1)
        ax.set_ylabel(title)
        ax.set_xlabel("Nivel de voz en sala (dB)")
        if key == "tail":
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
                [.1, .2, .3, .5, .75, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda x, _: f"{x:g}".replace(".", ",")))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        points = []
        for i, tag in enumerate(names):
            row = screen[tag]
            val = row[key] / screen["mix90"][key] if key == "tail" else row[key]
            best = tag == s["selection"]["state"]
            color = TEAL if best else GRAY if tag == "mix90" else ORANGE
            ax.scatter(row["voice"], val, s=100 if best else 30, color=color,
                       zorder=5 if best else 2, marker="*" if best else "o")
            points.append((row["voice"], val, color, str(i+1)))
        ax.margins(x=.13, y=.18)
        ax.set_xlim(-3.25, -.35)
        coords = ax.transData.transform([(x,y) for x,y,_,_ in points])
        used = list(coords)
        for (x, y, color, label), pt in zip(points, coords):
            for r in range(13, 120, 6):
                options = [r*np.array([np.cos(t), np.sin(t)]) for t in
                           np.pi*np.array([.25, .75, -.25, -.75, .5, -.5, 0, 1])]
                offset = next((d for d in options if
                               min(np.linalg.norm(pt+d-p) for p in used)>12.5), None)
                if offset is not None:
                    break
            used.append(pt+offset)
            ax.annotate(label, (x,y), xytext=offset*.72, textcoords="offset points",
                        ha="center", va="center", color=color, fontsize=9,
                        arrowprops=dict(arrowstyle="-",color=color,lw=.5) if r>16 else None)
    fig.suptitle("Selección en desarrollo  /  PyTorch FP32 · 140 salas y 393 archivos",
                 x=.02, ha="left", fontsize=14)
    for i in range(0, len(names), 5):
        txt = "       ".join(f"{j+1}   {names[j]}" for j in range(i, min(i+5, len(names))))
        fig.text(.03, -.032-.05*(i//5), txt, fontsize=10, color=GRAY)
    fig.savefig(OUT / "frontera.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def paired(s):
    tag = s["selected"]
    base, out = [read(f"{k}.scores.json") for k in ("mix90", tag)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
    style(axes)
    for ax, key, title in zip(axes, ("voice", "tail"), ("Voz (dB)", "Cola RMS · escala log")):
        x, y = (np.array([r[key] for r in rows]) for rows in (base, out))
        if key == "tail":
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.scatter(x, y, color=TEAL, s=18, alpha=.65)
        limits = [min(*x, *y), max(*x, *y)]
        ax.plot(limits, limits, ls="--", color=GRAY, lw=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("mix90")
        ax.set_ylabel(tag)
    fig.suptitle("Comparación por sala  /  ONNX streaming · 140 casos", x=.025, ha="left")
    fig.savefig(OUT / "salas.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    s = read("summary.json")
    curves(s)
    frontier(s)
    paired(s)
