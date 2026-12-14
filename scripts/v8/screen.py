"""Use every multireference and edge clip plus a fixed p232 subset."""
import sys
from measure import dataset, signals
from scripts.v7.probe import probe

rows = []
for group, stride in (("p232", 6), ("mt", 1), ("edges", 1)):
    subset = [r for r in dataset() if r["group"] == group][::stride]
    rows.extend((r, signals(r)) for r in subset)
rows.sort(key=lambda item: len(item[1][0]))
for name in sys.argv[1:]:
    probe(name, rows)
