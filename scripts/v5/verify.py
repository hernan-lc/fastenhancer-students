import json
from collections import Counter
import csv
import numpy as np
import onnx
from run_model import work, out, checked, session, write
from v4.stats import paired

controls = {"tiny": "tiny-rf50", "base": "base-rf", "small": "small-cal-enc"}


def check_stream(name):
    p = work / (name + ".onnx")
    onnx.checker.check_model(str(p))
    size = name.split("-")[0]
    ref = checked(size + ".onnx")

    def graph(path):
        g = onnx.load(path).graph
        return Counter(n.op_type for n in g.node), [list(t.dims) for t in g.initializer]

    ops, shapes = graph(p)
    other, ref_shapes = graph(ref)
    assert ops == other and sorted(shapes) == sorted(ref_shapes)
    run = session(p)
    x = np.random.default_rng(481).normal(0, 0.05, 512 * 32).astype(np.float32)
    y = run(x)
    assert np.any(y) and y.shape == x.shape
    assert not np.any(run(x * 0))
    np.testing.assert_array_equal(run(x), y)
    for hops in (2, 8, 21):
        i = hops * 512
        np.testing.assert_array_equal(run(x[:i])[:-512], y[: i - 512])
    return dict(ops=ops, reset=True, prefix_hops=[2, 8, 21], silence=True)


def summarize(root, screen):
    rows = []
    comparisons = {}
    checks = {}
    keys = {
        (r["group"], r["file"]) for r in map(json.loads, checked("valid.jsonl").open())
    }
    for f in sorted(root.glob("*.summary.json")):
        row = json.loads(f.read_text())
        name = row["name"]
        size = name.split("-")[0]
        clips = list(map(json.loads, (root / (name + ".jsonl")).open()))
        actual = {(r["group"], r["file"]) for r in clips}
        assert len(clips) == len(actual) == (537 if screen else 1017)
        assert actual <= keys and row["silence_peak"] == row["nonfinite"] == 0
        assert all(np.isfinite(r["peak"]) and r["peak"] < 1.25 for r in clips)
        refs = (
            [size + "-control"]
            if screen
            else [controls[size], size + "-pub", size + "-v3"]
        )
        if not screen and size != "small":
            refs.append(size + "-v2")
        if name not in refs:
            for ref in refs:
                comparisons[name + "__" + ref] = paired(root, name, ref)
            if not screen:
                checks[name] = check_stream(name)
                cpu = json.loads((root / (name + ".cpu.json")).read_text())
                refcpu = json.loads(
                    checked("metrics/" + controls[size] + ".cpu.json").read_text()
                )
                for key in ("deployed_params", "cache_bytes"):
                    assert cpu[key] == refcpu[key]
                cpu.pop("rtfs")
                parity = cpu.pop("parity")
                assert len(parity) == 65
                cpu["max_abs"] = max(x["max_abs"] for x in parity.values())
                assert cpu["max_abs"] < 1e-4 and cpu["xrt"] > 3
                assert cpu["ort_rss_delta_bytes"] > 0
                row.update(cpu)
        rows.append(row)
    with (root / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*rows)))
        w.writeheader()
        w.writerows(rows)
    write(root / "paired.json", comparisons)
    if checks:
        write(root / "checks.json", checks)


if __name__ == "__main__":
    summarize(out / "screen/metrics", True)
    summarize(out / "metrics", False)
