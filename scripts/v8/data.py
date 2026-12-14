"""Recover full room and dry signals from deterministic new training batches."""
import json
import multiprocessing as mp
from collections import Counter

import numpy as np
import soundfile as sf
from common import write
from generate import synthesize
from measure import root, dataset
from scripts.v4.pairs import records, check, digest, old, v


def prepare(block):
    start = block[0][0]["index"]
    if start >= 8192:
        samples, noise, mixture = synthesize(start)
    for j, item in enumerate(block):
        r, p, q = item
        check(item)
        if r["case"] == "silence":
            assert not sf.read(p)[0].any()
        if start < 7680:
            r["original"] = digest(old / "target_orig" / r["file"])
        else:
            x, rate = sf.read(p, dtype="float32")
            err = abs(x - mixture[j].numpy()).max()
            assert rate == 48000 and err <= 1/32768 + 1e-6, (p, err)
            r["replay_error"] = float(err)
            if r["case"] in ("speech_noise", "pause_mix"):
                room = (mixture[j] - noise[j]).numpy()
                dry = samples[j]["clean"].numpy()
                path = root / "targets" / r["file"]
                sf.write(path, np.stack([room, dry], 1), 48000, subtype="FLOAT")
                r["original"] = digest(path)
    return [r for r, _, _ in block]


if __name__ == "__main__":
    items = list(records())
    with mp.Pool(4) as pool:
        rows = []
        for block in pool.imap(prepare, [items[i:i+32] for i in range(0, len(items), 32)]):
            rows.extend(block)
            if len(rows) % 512 == 0:
                print(len(rows), flush=True)
    assert len(rows) == 15872
    assert {r["file"] for r in dataset()}.isdisjoint(x["file"] for x in rows)
    hashes = {x["sha256"] for x in rows if x["case"] != "silence"}
    assert not any(h in hashes for r in dataset() for h in r["hashes"].values())
    rng = np.random.default_rng(8103)
    rng.shuffle(rows)
    with (root / "train.jsonl").open("w") as f:
        for r in rows:
            start = int(rng.integers(95744-24000+1))
            if r["case"] == "pause_mix":
                start = max(0, min(sum(r["pause"])//2 - 12000, 71744))
            print(json.dumps(dict(r, start=start)), file=f)
    write(root / "audit.json", dict(counts=Counter(r["case"] for r in rows),
          manifests={k: digest(v / k) for k in ("old.jsonl", "new.jsonl")},
          replay_peak=max(r.get("replay_error", 0) for r in rows)))
