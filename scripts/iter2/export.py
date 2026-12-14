"""Use the standard cached model. No additional processing at inference."""
import sys

from scripts.fase_a import export
from scripts.fase_a.data import OUT
from scripts.iter2.bank import SEED, graph

export.SEED = SEED

if __name__ == "__main__":
    names = sys.argv[2:]
    if sys.argv[1] == "timing":
        links = []
        try:
            for name in ["mix90", "v9", "rts"]:
                dest = OUT / (name + ".onnx")
                dest.symlink_to(graph(name))
                links.append(dest)
            export.timing(["mix90", "v9", "rts", *names])
        finally:
            for link in links:
                link.unlink()
    else:
        assert sys.argv[1] == "export"
        for name in names:
            export.export(name)
            export.check(name)
