"""Fetch only the pinned source files needed to reconstruct the frozen bank."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


def git_blob(path):
    digest = sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def restore(destination, fetch=False):
    lock = json.loads(Path(__file__).with_name("archive-inputs.json").read_text())
    jobs = [(base, row) for base, rows in lock["files"].items() for row in rows]

    def acquire(job):
        base, row = job
        path = destination / row["local"]
        if not path.exists() and fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".partial")
            with urlopen(base + quote(row["remote"]), timeout=90) as source, temporary.open("wb") as sink:
                while chunk := source.read(1 << 20):
                    sink.write(chunk)
            if git_blob(temporary) != row["git_blob"]:
                raise ValueError(f"Downloaded source does not match the pinned Git blob: {path}")
            temporary.replace(path)
        if git_blob(path) != row["git_blob"]:
            raise ValueError(f"Local source does not match the pinned Git blob: {path}")

    with ThreadPoolExecutor(max_workers=4) as workers:
        for _ in workers.map(acquire, jobs):
            pass
    retrieval = destination / "synergy" / "retrieval.json"
    retrieval.write_text(json.dumps(lock["synergy_retrieval"], indent=2) + "\n")
    print("Verified", len(jobs), "pinned original archive files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download files missing from destination")
    args = parser.parse_args()
    restore(args.destination, args.fetch)
