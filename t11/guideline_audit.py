"""Count published guideline references without equating final and first-stage decisions."""
from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path

from study import read, write

COLUMNS = ("noisy_inclusion", "expert_inclusion", "fulltext_inclusion")


def inspect(folder, listing):
    downloads = {row["attributes"]["name"]: row["links"]["download"] for row in listing["data"]
                 if row["attributes"]["name"].endswith(".csv")}
    results = {}
    for name, url in sorted(downloads.items()):
        data = (folder / name).read_bytes()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252")
        rows = list(csv.DictReader(io.StringIO(text), delimiter=";"))
        results[name] = {
            "rows": len(rows),
            "class_counts": {column: Counter(row[column] for row in rows) for column in COLUMNS},
            "complete_title_and_abstract": sum(bool(row["title"].strip() and row["abstract"].strip())
                                               for row in rows),
            "keys_present": sum(bool(row["key"].strip()) for row in rows),
            "sha256": hashlib.sha256(data).hexdigest(),
            "download": url,
        }
    return {"source": "https://osf.io/vt3n4/", "works": results}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("listing", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, inspect(args.folder, read(args.listing)))


if __name__ == "__main__":
    main()
