"""Count text coverage in candidate original screening archives and labeled proxies."""

import argparse
from collections import Counter
import csv
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import unicodedata

MAHIDOL = ("SR1_abs_data.csv", "SR2_abs_data.csv", "OSR1_abs_data.csv",
           "OSR2_abs_data.csv", "OSR3_abs_data.csv")
RIS_FIELD = re.compile(r"^([A-Z0-9]{2})  - ?(.*)$")


def normalize_title(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def summarize(records):
    keys = [normalize_title(title) for title, _ in records]
    frequencies = Counter(keys)
    with_text = [i for i, (_, abstract) in enumerate(records) if keys[i] and abstract.strip()]
    return {"references": len(records), "with_title_and_abstract": len(with_text),
            "unique_titles_with_text": sum(frequencies[keys[i]] == 1 for i in with_text),
            "repeated_title_keys": sum(c > 1 for k, c in frequencies.items() if k)}


def mahidol_inventory(folder):
    result = {}
    csv.field_size_limit(20_000_000)
    for name in MAHIDOL:
        path = folder / name
        with path.open(encoding="utf-8-sig", newline="") as csvfile:
            records = list(csv.DictReader(csvfile))
        counts = Counter(row["y"] for row in records)
        if counts.keys() - {"0", "1"}:
            raise ValueError(f"Unexpected reference categories in {name}")
        result[name] = {"sha256": sha256(path.read_bytes()).hexdigest(),
                        "colliding_record_ids": len(records) - len({r["rec_number"] for r in records}),
                        "published_eligible": summarize([(r["title"], r["abstract"]) for r in records
                                                         if r["y"] == "1"]),
                        "published_ineligible": summarize([(r["title"], r["abstract"]) for r in records
                                                           if r["y"] == "0"])}
    return result


def ris_records(data):
    record = {}
    field = None
    for line in data.decode("utf-8-sig", errors="replace").splitlines():
        match = RIS_FIELD.match(line)
        if match:
            field, value = match.groups()
            if field == "TY":
                record = {}
            elif field == "ER":
                yield record
                record = {}
            elif field in {"TI", "T1", "CT", "AB", "N2", "DO", "AN", "ID"}:
                record[field] = value.strip()
        elif field in record and line.strip():
            record[field] += " " + line.strip()


def vembye_inventory(folder, tree):
    records_by_file = {}
    for node in tree["tree"]:
        name = node["path"]
        path = folder / name
        if path.suffix.lower() != ".ris" or not path.is_file():
            continue
        data = path.read_bytes()
        digest = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != node["sha"]:
            raise ValueError(f"Unexpected Git blob for {name}")
        rows = list(ris_records(data))
        title_abstract = [(r.get("TI") or r.get("T1") or r.get("CT", ""),
                           r.get("AB") or r.get("N2", "")) for r in rows]
        records_by_file[name] = {"git_blob": digest} | summarize(title_abstract)
    return {"git_tree": tree["sha"], "files": records_by_file}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.downloads
    tree = json.loads((root / "vembye-tree.json").read_text())
    result = {"mahidol": mahidol_inventory(root), "vembye": vembye_inventory(root / "vembye", tree)}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
