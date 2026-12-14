import sys, subprocess, json
from pairs import work, out
from v3 import bench

bench.w = work
bench.a = out
for name in sys.argv[2:]:
    export = sys.argv[1] == "export"
    bench.bench(
        name,
        export_only=export,
        producer="student-v4" if not name.endswith("-v3") else "student-v3",
    )
    if not export:
        p = out / "metrics" / (name + ".cpu.json")
        s = json.loads(p.read_text())
        s["ort_rss_delta_bytes"] = int(
            subprocess.check_output(
                [sys.executable, "scripts/v3/memory.py", str(work / (name + ".onnx"))]
            )
        )
        bench.write(p, s)
