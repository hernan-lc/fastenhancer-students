"""Remove only known disposable files from the dedicated temporary cache."""
from scripts.iter2.results import OUT, read
from scripts.iter_final.data import CACHE


def clean():
    assert CACHE.resolve() != OUT.resolve()
    assert (OUT / "MANIFEST.json").is_file()
    assert read("summary.json")["selected"]
    names = {"hashes.npy", "labels.npy", "ready", "vi-in.npy", "vi-out.npy",
             "timing-first.json", "pilot-screen.log", "interp.log", "three.log", "voz.pth"}
    for r in read("p232.json"):
        assert r["file"].startswith("p232_") and "/" not in r["file"]
        names.add(r["file"] + ".npy")
    for p in OUT.glob("*.config.json"):
        stem = p.name.split(".")[0]
        names.update({stem + ".log", stem + ".pth", stem + "-screen.log"})
    for p in OUT.glob("*.weights.json"):
        names.add(p.name.split(".")[0] + ".pth")
    for p in CACHE.iterdir():
        if p.name in names and p.is_file():
            p.unlink()
    CACHE.rmdir()


if __name__ == "__main__":
    clean()
