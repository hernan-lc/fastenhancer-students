"""Trade residual noise for preservation from the matched teacher arm."""
import sys

from blend import blend
from measure import dataset, signals, root
from probe import probe

(root / "grid").mkdir(exist_ok=True)
rows = []
for group, stride in (("p232", 6), ("mt", 1), ("edges", 1)):
    rows.extend((r, signals(r)) for r in [v for v in dataset() if v["group"] == group][::stride])
rows.sort(key=lambda item: len(item[1][0]))
for i, direct, percent, anchor in [
    (6, "medium-mix-384", 30, "medium-teacher-192"),
    (7, "medium-mix-384", 50, "medium-teacher-192"),
    (8, "medium-teacher-192", 60, "medium-div2"),
    (9, "medium-mix-640", 40, "medium-teacher-192"),
    (10, "medium-mix-192", 40, "medium-teacher-192"),
    (11, "medium-mix-384", 65, "medium-teacher-192"),
]:
    if len(sys.argv) > 1 and str(i) not in sys.argv[1:]:
        continue
    blend(i, direct, percent, anchor)
    probe(f"medium-blend-{i}", rows, folder="grid")
