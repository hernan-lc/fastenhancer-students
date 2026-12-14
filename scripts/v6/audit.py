"""Pin input weights, manifests and all validation signals before inference."""
import json
import shutil
import sys

from common import home, init, sha, write
from measure import dataset, signals, root

v5 = home / "artifacts/student-v5"
manifest = v5 / "MANIFEST.json"
v3 = home / "artifacts/student-v3"
teacher = home / "repos/voice-isolator/models/denoiser_realtime.safetensors"
expected = {
    manifest: "1c82bb95d51571e66072843e7f52e05afa3df09002e4e70a13e4310e481f7bae",
    init("medium", "pub"): "84e77dedec6698b0a587ce6fd7cf7963a1dbbf3f2d73c96c78e936b95ce8c548",
    init("large", "pub"): "e0f5d61219a7ace130015f137a2403436e51a4137561a2e44f73f5637df2de51",
    v3 / "old.jsonl": "e32c9f4b2f05959ce20403cd3fff18540fab900d9614ec3fd90112f0fb463064",
    v3 / "new.jsonl": "ca6d6250ffbcb43c483b85877af42a719828a113fac2e54c571367690c00fb40",
    teacher: "76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f",
}
for path, digest in expected.items():
    assert sha(path) == digest, path
files = json.loads(manifest.read_text())["files"]
names = [f"{s}.{ext}" for s in ("tiny", "base", "small") for ext in ("pth", "onnx")]
for name in [*names, "valid.jsonl"]:
    src = v5 / name
    expected[src] = files[name]["sha256"]
    assert sha(src) == expected[src]
    if "--copy" in sys.argv:
        shutil.copy2(src, root / name)
    assert sha(root / name) == expected[src]
for row in dataset():
    signals(row)
write(root / "inputs.json", {str(p): h for p, h in expected.items()})
