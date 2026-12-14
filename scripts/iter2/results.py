"""Development comparisons with paired uncertainty and independent streaming gates."""
import json
import sys

import numpy as np

from scripts.fase_a.data import OUT
from scripts.fase_a.audit import sha
from scripts.fase_a.stats import ci, weights
from scripts.iter2.bank import SEED
from scripts.v3.common import write

REFS = ["input", "mix90", "v9", "vi", "rts"]
LIMITS = dict(tail_ratio=1.5, voice=-1.5, p232=19.8)
METRICS = ("tail", "voice", "active", "dry", "room_dry", "preserve", "gain",
           "err", "clean_db", "clean_si", "noise", "pause", "normalized")


def read(name):
    return json.loads((OUT / name).read_text())


def collect_logs():
    runs = {}
    for f in sorted(OUT.glob("*.config.json")):
        cfg = json.loads(f.read_text())
        log = list(map(json.loads, (OUT / (cfg["name"] + ".jsonl")).read_text().splitlines()))
        assert log[-1]["step"] == cfg["steps"]
        assert all(np.isfinite(list(r.values())).all() for r in log)
        runs[cfg["name"]] = dict(config=cfg, monitors=[r for r in log if "voice" in r],
                                 verified_labels=cfg["steps"] * 7,
                                 retries=sum(r.get("retries", 0) for r in log),
                                 GB=max(r.get("GB", 0) for r in log),
                                 train_seconds=sum((b["step"]-a["step"])*b["seconds"]
                                                   for a, b in zip(log, log[1:])))
    return runs


def summarize(candidates):
    finalists = {
        "sala75": dict(state="mix90-recorrido-75", weights=dict(recorrido=.75, mix90=.25)),
        "sala90": dict(state="v9-recorrido-90", weights=dict(recorrido=.9, v9=.1)),
        "voz": dict(state="v9-mix90-ajuste-80-92", weights=dict(ajuste=.736, mix90=.184, v9=.08)),
        "equilibrio": dict(state="v9-mix90-ajuste-75-94", weights=dict(ajuste=.705, mix90=.235, v9=.06)),
    }
    for tag in candidates:
        finalists[tag]["sha256"] = {ext: sha(OUT / (tag + "." + ext)) for ext in ("pth", "onnx")}
        write(OUT / f"{tag}.weights.json", finalists[tag])
    selection = finalists[candidates[0]]
    data = read("valid.json")
    files = read("p232.json")
    w = weights(data)
    assert len(data) == 140 and len(files) == 393
    assert {r["seed"] for r in data} == {SEED}
    idx = np.random.default_rng(SEED+1).integers(len(files), size=(10000, len(files)),
                                                 dtype=np.int32)
    rooms, p232, deltas = {}, {}, {}
    samples, dev = {}, {}
    for tag in REFS + candidates:
        rows = read(tag + ".scores.json")
        assert [(r["i"], r["room"]) for r in rows] == [(r["i"], r["room"]) for r in data]
        for r in rows:
            r["normalized"] = r["tail"] / max(r["voice_rms"], 1e-12)
        rooms[tag] = dict(n=len(rows), clipped=sum(r["clip"] for r in rows),
                          peak=max(r["peak"] for r in rows),
                          voice_below_3=sum(r["voice"] < -3 for r in rows),
                          tail_p95=np.quantile([r["tail"] for r in rows], .95))
        samples[tag] = {}
        for k in METRICS:
            v = np.asarray([r[k] for r in rows])
            samples[tag][k] = w @ v / w.sum(1)
            rooms[tag][k] = dict(mean=v.mean(), median=np.median(v), ci=ci(samples[tag][k]),
                                 p05=np.quantile(v, .05), p95=np.quantile(v, .95))
        for group in ("aachen", "pyroom"):
            sub = [r for r in rows if r["room"].startswith(group)]
            rooms[tag][group] = dict(n=len(sub), **{k: np.mean([r[k] for r in sub])
                                                    for k in ("tail", "voice")})
        dry = read(tag + ".p232.json")
        assert [r["file"] for r in dry] == [r["file"] for r in files]
        v = dev[tag] = np.asarray([r["si"] for r in dry])
        p232[tag] = dict(n=len(dry), mean=v.mean(), median=np.median(v), ci=ci(v[idx].mean(1)),
                         p05=np.quantile(v, .05), clipped=sum(r["clip"] for r in dry),
                         peak=max(r["peak"] for r in dry))
    for tag in candidates:
        deltas[tag] = {}
        for ref in REFS[1:]:
            d = dev[tag] - dev[ref]
            delta = dict(p232=dict(diff=d.mean(), ci=ci(d[idx].mean(1)), wins=int((d>0).sum())))
            for k in METRICS:
                a, b = samples[tag][k], samples[ref][k]
                x, y = rooms[tag][k]["mean"], rooms[ref][k]["mean"]
                delta[k] = dict(diff=x-y, ci=ci(a-b))
                if k in ("tail", "normalized"):
                    delta[k].update(ratio=x/y, ratio_ci=ci(a/b))
            cand_rows, ref_rows = (read(n + ".scores.json") for n in (tag, ref))
            delta["voice"]["higher"] = sum(a["voice"] > b["voice"]
                                           for a, b in zip(cand_rows, ref_rows, strict=True))
            deltas[tag][ref] = delta
    parity, decision = {}, {}
    for tag in candidates:
        p = parity[tag] = read(tag + ".parity.json")
        stream = (p["max_abs"] < 1e-3 and p["max_rms"] < 1e-5 and p["reset"] and
                  p["silence"] and p["prefix_hops"] == [6, 11, 21] and len(p["parity"]) == 24)
        ratio = deltas[tag]["mix90"]["tail"]["ratio"]
        db, si = rooms[tag]["voice"]["mean"], p232[tag]["mean"]
        meets = (ratio <= LIMITS["tail_ratio"] and db >= LIMITS["voice"] and si >= LIMITS["p232"])
        decision[tag] = dict(tail_ratio=ratio, voice=db, p232=si, streaming=stream,
                             meets=bool(meets), clip=rooms[tag]["clipped"]+p232[tag]["clipped"])
    summary = dict(seed=SEED, limits=LIMITS, scores=rooms, p232=p232, effects=deltas,
                   parity=parity, timing=read("timing.json"), decision=decision,
                   runs=collect_logs(), selected=candidates[0], selection=selection, finalists=finalists,
                   screening={p.name.split(".")[0]: json.loads(p.read_text())["stats"]
                              for p in sorted(OUT.glob("*.screen.json"))})
    write(OUT / "summary.json", summary)
    print(decision)


if __name__ == "__main__":
    summarize(sys.argv[1:])
