"""Audit original 64-example blocks against v2's unmixed speech targets."""

import json
from collections import Counter

import numpy as np
import torch
from common import a, d, old, read, sha, w


def audit_old():
    for start in range(0, 7680, 64):
        if start % 2048 == 0:
            records = list(map(json.loads, (old / f"manifest-{start:06}.jsonl").open()))
        draws = torch.rand(
            64, generator=torch.Generator().manual_seed(20251212 + start + 63)
        )
        for j, draw in enumerate(draws):
            r = records[(start + j) % 2048]
            i = start + j
            assert r["index"] == i
            f = r["file"]
            x = read(old / "train_noisy" / f)
            ref = read(old / "target_orig" / f)
            case = (
                "clean_only"
                if draw < 0.10
                else "noise_only"
                if draw < 0.20
                else "silence"
                if draw < 0.25
                else "speech_noise"
            )
            if not x.any():
                case = "silence"
            elif not ref.any():
                case = "noise_only"
            elif np.array_equal(x, ref):
                case = "clean_only"
            assert (case == "silence") == (not x.any()), i
            assert (case in ("silence", "noise_only")) == (not ref.any()), i
            if not r["is_reverb"] and case == "clean_only":
                assert np.array_equal(x, ref)
            sources = {
                k + "/" + f0: sha(d / "splits/train" / k / f0)
                for k in ["clean", "noise"]
                for f0 in r[k + "_sources"]
            }
            yield {
                "index": i,
                "file": f,
                "case": case,
                "sources": sources,
                "reverb": r["is_reverb"] and case in ("speech_noise", "clean_only"),
                "sha256": sha(old / "train_noisy" / f),
                "teacher_sha256": sha(old / "train_clean" / f),
            }


def new():
    for i in range(8192, 16384, 32):
        for r in map(json.loads, (w / f"{i}.jsonl").open()):
            f = r["file"]
            assert r["sha256"] == sha(w / "noisy" / f)
            r.update(
                teacher_sha256=sha(w / "teacher" / f),
                precision="fp32" if (w / (f + ".fp32")).exists() else "fp16",
            )
            yield r


if __name__ == "__main__":
    import sys

    name = sys.argv[1]
    rows = list(audit_old() if name == "old" else new())
    print(name, len(rows), Counter(r["case"] for r in rows))
    (a / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
