"""Check all 72 room clips before shortlisting supplemental blends."""
import sys

from measure import dataset, signals, root
from probe import probe

(root / "focus").mkdir(exist_ok=True)
rows = [(r, signals(r)) for r in dataset() if r["group"] in ("edges", "mt")]
rows.sort(key=lambda item: len(item[1][0]))
for name in sys.argv[1:]:
    probe(name, rows, folder="focus")
