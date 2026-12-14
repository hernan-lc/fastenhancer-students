"""Recover missing legacy RIR IDs only after confirming the regenerated waveforms."""

import json
import multiprocessing
import random

import numpy as np
import torch
from common import a, old, read, sha
from generate import SNRMixer, ds, h

m = SNRMixer(
    sr=h.sampling_rate,
    **h.snr_mixer,
    clean_only_prob=h.clean_only_prob,
    noise_only_prob=h.noise_only_prob,
    silence_prob=h.silence_prob,
    reverb=h.reverb,
)
records = list(map(json.loads, (a / "old.jsonl").open()))


def replay(start):
    rows = []
    for i in range(start, start + 64):
        random.seed(20251212 + i)
        np.random.seed(20251212 + i)
        torch.manual_seed(20251212 + i)
        rows.append(ds[i])
    _, noise, x = m(
        *(torch.stack([r[k] for r in rows]) for k in ["clean", "noise", "rir"]),
        torch.tensor([r["is_reverb"] for r in rows]),
    )
    results = []
    for j, row in enumerate(rows):
        r = records[start + j]
        err = float(
            np.max(np.abs(read(old / "train_noisy" / r["file"]) - x[j].numpy()))
        )
        assert err < 1e-5, (start + j, err)
        for k in ["clean", "noise"]:
            assert all(k + "/" + f in r["sources"] for f in row["filename"][k])
        if row["is_reverb"]:
            f = row["filename"]["rir"]
            r["sources"]["rir/" + f] = sha(ds.rir_dir / f)
        r["snr_draw"] = m.last_snr[j]
        r["replay_max_abs"] = err
        case = (
            "silence"
            if not x[j].any()
            else "noise_only"
            if torch.equal(x[j], noise[j])
            else "clean_only"
            if not noise[j].any()
            else "speech_noise"
        )
        if r["case"] != case:
            print("reclassified", start + j, r["case"], case, flush=True)
        r["case"] = case
        r["reverb"] = row["is_reverb"] and case in ("clean_only", "speech_noise")
        results.append(r)
    return results


if __name__ == "__main__":
    with multiprocessing.Pool(4) as pool:
        output = []
        for batch in pool.imap(replay, range(0, 7680, 64)):
            output.extend(batch)
            if len(output) % 640 == 0:
                print(len(output), flush=True)
    tmp = a / "legacy.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in output))
    tmp.replace(a / "old.jsonl")
