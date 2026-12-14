"""Recheck the exact validation files under the development allowlist."""

import json
from common import paths
from pairs import digest, v, out

rows = []
for group, dirs in paths.items():
    for f in sorted(dirs[0].glob("p232_*.wav" if group == "p232" else "*.wav")):
        if group == "mt" and "snr" not in f.name:
            continue
        rows.append(
            dict(
                group=group,
                file=f.name,
                hashes={str(folder): digest(folder / f.name) for folder in dirs},
            )
        )
assert len(rows) == 1017 and rows == list(map(json.loads, (v / "valid.jsonl").open()))
(out / "valid.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
