"""Percentile cluster bootstrap. Retain file weighting, including the AIR office group."""
import json
import sys
from itertools import combinations

import numpy as np
from scripts.fase_a.data import OUT


def weights(rows):
    labels, idx = np.unique([r["room"] for r in rows], return_inverse=True)
    n = len(labels)
    w = np.random.default_rng(67130421).multinomial(n, np.full(n, 1/n), 10000)
    return w[:, idx]


def ci(v):
    return [float(x) for x in np.quantile(v, [.025, .975])]


def compare(names):
    data = {tag:json.loads((OUT/(tag+".scores.json")).read_text()) for tag in names}
    scores, samples = {}, {}
    ref = data["input"]
    assert len(ref) == 140
    w = weights(ref)
    for tag, a in data.items():
        assert [(r["room"], r["i"]) for r in a] == [(r["room"], r["i"]) for r in ref]
        scores[tag], samples[tag] = {}, {}
        for k in ("tail", "voice", "room_dry", "dry", "gain", "preserve", "pause", "noise",
                  "err", "clean_db", "clean_si", "audible", "normalized", "clip"):
            if k == "normalized":
                vals = np.array([r["tail"]/max(1e-12, r["voice_rms"]) for r in a])
            else:
                vals = np.array([r.get(k, np.nan) for r in a])
            mask = np.isfinite(vals)
            v = vals[mask]
            u = w[:, mask]
            sample = (u @ v) / u.sum(1)
            samples[tag][k] = sample
            scores[tag][k] = dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)),
                                  ci=ci(sample), p05=float(np.quantile(v, .05)))
        scores[tag].update(clipped=sum(r["clip"] for r in a), peak=max(r["peak"] for r in a),
                           low=sum(r["clean_db"] < -6 for r in a),
                           air=float(np.mean([r["tail"] for r in a if r["room"].startswith("aachen")])),
                           sim=float(np.mean([r["tail"] for r in a if r["room"].startswith("pyroom")])))
    effects = {}
    for b, a in combinations(names, 2):
        d = effects[a+"-"+b] = {}
        for k in samples[a]:
            d[k] = dict(diff=scores[a][k]["mean"]-scores[b][k]["mean"],
                        ci=ci(samples[a][k]-samples[b][k]))
            if k in ("tail", "normalized"):
                d[k].update(ratio=scores[a][k]["mean"]/scores[b][k]["mean"],
                            ratio_ci=ci(samples[a][k]/samples[b][k]))
        d["wins"] = sum(i["tail"] < j["tail"] for i, j in zip(data[a], data[b]))
    (OUT/"summary.json").write_text(json.dumps(dict(scores=scores, effects=effects),
                                              indent=2, allow_nan=False))
    for tag, s in scores.items():
        print(tag, [round(s[k]["mean"], 7) for k in ("tail","voice","dry","gain","preserve",
                                                       "err","clean_db","clean_si","noise","pause")],
              s["clipped"], s["low"])
    if "rts" in scores:
        s = scores["rts"]
        print(effects["rts-v9"]["tail"], effects["rts-v9"]["normalized"])
        positive = (effects["rts-v9"]["tail"]["ci"][1] < 0 and s["err"]["mean"] <= .022
                    and s["clean_db"]["median"] > -3 and s["low"] < .05*len(ref))
        print("A positiva" if positive else "A negativa")


if __name__ == "__main__":
    compare(sys.argv[1:])
