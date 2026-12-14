"""Audit only training pauses, grouped by RIR and time from dry offset."""
import csv
import json
from collections import defaultdict

import numpy as np
from scripts.v9.train import root, example

groups = defaultdict(list)
for row in map(json.loads, (root / "train.jsonl").open()):
    if row["case"] != "pause_mix":
        continue
    x, room, teacher, dry, mask, *_ = example(row)
    assert not dry[mask > 0].any()
    floor = .001 * (np.mean(x*x)+1e-5) + 1e-7
    weight = np.repeat(floor/(floor+(room.reshape(-1, 480)**2).mean(1)), 480)
    idx = np.flatnonzero(mask)
    for part, where in [("first100ms", idx[:4800]), ("later", idx[4800:])]:
        rms = [np.sqrt(np.mean(s[where]**2)) for s in (x, room, teacher, dry)]
        groups[row["reverb"], part].append(rms + [weight[where].mean()])
with (root / "pause_train.csv").open("w") as f:
    out = csv.writer(f)
    out.writerow(["rir", "part", "n", "mix", "room", "teacher", "dry", "weight"])
    for key, values in sorted(groups.items()):
        out.writerow([*key, len(values), *np.mean(values, axis=0)])
