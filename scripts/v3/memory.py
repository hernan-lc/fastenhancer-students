"""Isolated ORT process, incremental RSS after session creation and warmup."""

import json
import subprocess
import sys
from pathlib import Path

from streaming import Stream
import soundfile as sf

root = Path.home() / "artifacts/student-v3"


def rss():
    return (
        int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0]) * 1024
    )


def measure(p):
    x, sr = sf.read(
        Path.home()
        / "datasets/v2/processed/eval/voicebank-demand-dev-p232-48k/noisy_testset_wav/p232_001.wav",
        dtype="float32",
    )
    assert sr == 48000
    before = rss()
    run = Stream(p)
    run(x)
    return rss() - before


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(measure(Path(sys.argv[1])))
    else:
        for f in sorted((root / "metrics").glob("*.cpu.json")):
            p = root / "work" / (f.name.split(".")[0] + ".onnx")
            result = json.loads(f.read_text())
            result["ort_rss_delta_bytes"] = int(
                subprocess.check_output([sys.executable, __file__, str(p)])
            )
            f.write_text(json.dumps(result, indent=2))
