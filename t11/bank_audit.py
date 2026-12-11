"""Inventory first-stage labels in the pinned SYNERGY+ v4.0 release."""
import argparse
from collections import Counter
import csv
from hashlib import sha1
import io
from pathlib import Path

from study import read, write

RELEASE = "d6c46f32bd0e325a64eafa9da6dd3bdb9db5579f"


def inventory(tree, folder):
    if tree["sha"] != RELEASE or tree["truncated"]:
        raise ValueError("Expected the complete pinned SYNERGY+ v4.0 tree")
    blobs = {item["path"]: item["sha"] for item in tree["tree"] if item["type"] == "blob"}
    candidates = {}
    for name in sorted(path for path in blobs if path.endswith("/labels.csv")):
        data = (folder / name).read_bytes()
        if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blobs[name]:
            raise ValueError(f"Release digest mismatch for {name}")
        labels = Counter(row["label_abstract_included"]
                         for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        if set(labels) - {"0", "1", ""}:
            raise ValueError(f"Unexpected first-stage labels in {name}")
        review = name.split("/")[0]
        candidates[review] = {
            "released_advances": labels["1"], "released_drops": labels["0"],
            "missing_abstract_labels": labels[""],
            "both_classes_complete": bool(labels["1"] and labels["0"] and not labels[""]),
            "labels_git_blob": blobs[name],
        }
    complete = {name: row for name, row in candidates.items() if row["both_classes_complete"]}
    largest = max(complete, key=lambda name: complete[name]["released_advances"])
    return {
        "release": RELEASE, "repository": "https://github.com/asreview/synergy-dataset",
        "review_entries": len(candidates), "complete_first_stage_label_entries": len(complete),
        "released_advances_in_complete_entries": sum(r["released_advances"] for r in complete.values()),
        "largest_released_advance_count": {"entry": largest, "count": complete[largest]["released_advances"]},
        "scope": ("Upper bounds before verifying stage provenance, permitted text, "
                  "intervention eligibility, family grouping, and prior use."),
        "candidates": candidates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("git_tree", type=Path)
    parser.add_argument("release_files", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, inventory(read(args.git_tree), args.release_files))


if __name__ == "__main__":
    main()
