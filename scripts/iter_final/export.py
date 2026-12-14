"""Use Fase A parity and timing on the new bank. Baselines remain read-only."""

import sys

from scripts.fase_a import export as phase
from scripts.fase_a.data import OUT
from scripts.iter_final.bank import SEED
from scripts.iter_final.evaluate import graph

phase.SEED = SEED


if __name__ == "__main__":
    if sys.argv[1] == "timing":
        refs = ["v9", "rts", "dry"]
        links = []
        try:
            for name in refs:
                dest = OUT / (name + ".onnx")
                dest.symlink_to(graph(name))
                links.append(dest)
            phase.timing(refs + sys.argv[2:])
        finally:
            for link in links:
                link.unlink()
    else:
        for name in sys.argv[1:]:
            phase.export(name)
            phase.check(name)
