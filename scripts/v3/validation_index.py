"""Fingerprint exactly the authorized dev/valid pairs."""

import json

from common import a, paths, sha

records = []
for key, folders in paths.items():
    for p in sorted(folders[0].glob("p232_*.wav" if key == "p232" else "*.wav")):
        if key == "mt" and "snr" not in p.name:
            continue
        records.append(
            {
                "group": key,
                "file": p.name,
                "hashes": {str(parent): sha(parent / p.name) for parent in folders},
            }
        )
assert len(records) == 1017
(a / "valid.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
