"""Regression checks for targets, calibration and streamed output."""

import json
from collections import Counter
import numpy as np
import torch
from adapt import target
from common import state
from grid import path
from pairs import out, work
from stream import session


def check_targets():
    x = np.arange(1, 9, dtype=np.float32)
    y = -x
    for case, expected in (
        ("clean_only", x),
        ("noise_only", x * 0),
        ("silence", x * 0),
    ):
        np.testing.assert_array_equal(target(dict(case=case), x, y, 2, True), expected)
    for snr, expected in [(19.9, y), (20, 0.7 * y + 0.3 * x)]:
        np.testing.assert_allclose(
            target(dict(case="speech_noise", snr_draw=snr), x, y, 2, True), expected
        )
    r = dict(case="pause_mix", pause=[6, 10])
    for offset in [0, 3, 6, 7, 10, 12]:
        idx = offset + np.arange(8)
        expected = np.where((idx >= 6) & (idx < 10), 0, y)
        np.testing.assert_array_equal(target(r, x, y, offset, True), expected)
        np.testing.assert_array_equal(target(r, x, y, offset, False), -x)


def check_bn():
    for size in ("tiny", "base", "small"):
        start = state(path(size + ("-pub" if size == "small" else "-v2")))
        for k in ([2, 4, 6] if size == "small" else [1, 2, 3, 4]):
            name = f"{size}-a{k}"
            direct, cal, restored = [
                state(path(name + suffix)) for suffix in ("", "-cal", "-bn")
            ]
            for key, t in direct.items():
                if key.endswith(("running_mean", "running_var", "num_batches_tracked")):
                    assert torch.equal(start[key], restored[key])
                    if key.endswith("num_batches_tracked"):
                        assert cal[key].item() == 16
                else:
                    assert torch.equal(t, cal[key]) and torch.equal(t, restored[key])
                assert torch.isfinite(cal[key]).all()
        selected = state(path(size + "-v3"))
        check = state(path(size + ("-a4" if size == "small" else "-a4-bn")))
        assert all(torch.equal(check[key], t) for key, t in selected.items())


def check_outputs():
    keys = {
        (r["group"], r["file"]) for r in map(json.loads, (out / "valid.jsonl").open())
    }
    assert len(keys) == 1017
    for p in (out / "metrics").glob("*.jsonl"):
        rows = list(map(json.loads, p.open()))
        assert (
            len(rows) == len(keys) and {(r["group"], r["file"]) for r in rows} == keys
        )
        assert Counter(r["case"] for r in rows if "case" in r) == dict(
            clean_only=12, noise_only=12, pause_mix=12, silence=4
        )
        assert all(r["peak"] == 0 for r in rows if r.get("case") == "silence")
        run = session(work / (p.stem + ".onnx"))
        x = np.random.default_rng(481).normal(0, 0.05, 512 * 8).astype(np.float32)
        y = run(x)
        assert y.shape == x.shape and np.any(y)
        assert not np.any(run(x * 0))
        np.testing.assert_array_equal(y, run(x))
        # The last aligned hop of the short clip uses a zero flush instead of real input.
        np.testing.assert_array_equal(y[:-1024], run(x[:-512])[:-512])


if __name__ == "__main__":
    check_targets()
    check_bn()
    check_outputs()
