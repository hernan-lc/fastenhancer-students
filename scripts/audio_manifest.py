"""Inventory local audio files without decoding or modifying them."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import soundfile as sf


AUDIO_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".ogg", ".opus", ".mp3", ".au", ".caf"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as audio:
        for chunk in iter(lambda: audio.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raise_walk_error(error):
    raise error


def scan(root: Path, group_depth: int):
    if not root.is_dir():
        raise NotADirectoryError(root)
    for directory, subdirs, files in os.walk(root, onerror=raise_walk_error):
        subdirs.sort()
        for filename in sorted(files):
            path = Path(directory) / filename
            if path.suffix.lower() not in AUDIO_EXTENSIONS or path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root)
            info = sf.info(path)
            record = {
                "path": relative.as_posix(),
                "sha256": sha256_file(path),
                "duration_seconds": info.frames / info.samplerate,
                "sample_rate": info.samplerate,
                "channels": info.channels,
            }
            if group_depth:
                record["group"] = "/".join(relative.parent.parts[:group_depth]) or "."
            yield record


def report(manifests):
    groups = defaultdict(lambda: {"files": 0, "seconds": 0.0})
    by_hash = defaultdict(list)
    for manifest in manifests:
        with manifest.open(encoding="utf-8") as records:
            for line_number, line in enumerate(records, start=1):
                try:
                    record = json.loads(line)
                    group = groups[record.get("group", ".")]
                    group["seconds"] += record["duration_seconds"]
                    group["files"] += 1
                    by_hash[record["sha256"]].append({
                        "manifest": str(manifest),
                        "path": record["path"],
                    })
                except (AttributeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{manifest}:{line_number}: invalid record ({error})") from error
    return {
        "groups": {
            name: {"files": stats["files"], "hours": stats["seconds"] / 3600}
            for name, stats in sorted(groups.items())
        },
        "duplicates": {
            digest: paths for digest, paths in sorted(by_hash.items()) if len(paths) > 1
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan_parser = commands.add_parser("scan", help="write JSONL to stdout")
    scan_parser.add_argument("root", type=Path)
    scan_parser.add_argument("--group-depth", type=int, default=0,
                             help="group by the first N parent directories below root")
    report_parser = commands.add_parser("report", help="report hours and duplicate hashes")
    report_parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()

    try:
        if args.command == "scan":
            if args.group_depth < 0:
                parser.error("--group-depth must be nonnegative")
            for record in scan(args.root, args.group_depth):
                print(json.dumps(record))
        else:
            print(json.dumps(report(args.manifests), indent=2))
    except (OSError, ValueError, sf.LibsndfileError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
