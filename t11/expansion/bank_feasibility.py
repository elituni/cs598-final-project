"""Check text-complete archive sizes and duplication before any evaluation votes exist."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from zipfile import ZipFile

from source_inventory import normalize_title, ris_records


def complete_synergy(archive, labels):
    with labels.open(encoding="utf-8-sig", newline="") as source:
        first_stage = {}
        for row in csv.DictReader(source):
            work = row["openalex_id"].lower()
            if work:
                if work in first_stage:
                    if first_stage[work] != row["label_abstract_included"]:
                        raise ValueError(f"Conflicting first-stage decisions in {labels.parent.name}")
                first_stage[work] = row["label_abstract_included"]

    for path in archive:
        with ZipFile(path) as zipped:
            for member in zipped.namelist():
                if not member.endswith(".json"):
                    continue
                for work in json.loads(zipped.read(member)):
                    label = first_stage.get((work.get("id") or "").lower())
                    if (label in ("0", "1") and work.get("title")
                            and work.get("abstract_inverted_index")
                            and (work.get("open_access") or {}).get("is_oa")):
                        yield label, work["title"]


def stage_from_filename(path):
    name = path.name.lower()
    if "excl" in name:
        return "0"
    if "incl" in name:
        return "1"
    return None


def complete_vembye(paths):
    for path in paths:
        label = stage_from_filename(path)
        if label is None:
            continue
        for row in ris_records(path.read_bytes()):
            title = row.get("TI") or row.get("T1") or row.get("CT")
            if title and (row.get("AB") or row.get("N2")):
                yield label, title


def deduplicate(records):
    by_title = defaultdict(set)
    multiplicity = Counter()
    for label, title in records:
        key = normalize_title(title)
        if key:
            by_title[key].add(label)
            multiplicity[label] += 1
    sets = [{title for title, votes in by_title.items() if votes == {label}}
            for label in ("0", "1")]
    return sets, sum(len(c) > 1 for c in by_title.values()), multiplicity


def scan(folder, synergy_labels, topic):
    entries = {}
    advances = {}
    works_root = folder / "synergy"
    retrieval = json.loads((works_root / "retrieval.json").read_text())
    for name, meta in topic["candidates"].items():
        verified = [works_root / file for file, status in retrieval.items()
                    if file.split("/")[0] == name and status == "verified"]
        if not verified:
            continue
        classes, conflicts, totals = deduplicate(complete_synergy(verified, synergy_labels / name / "labels.csv"))
        key = f"synergy/{name}"
        entries[key] = {"title": meta["title"], "doi": meta["doi"], "topic_screen": meta["status"],
                        "text_provenance": "released raw OA abstracts",
                        "advance": len(classes[1]), "drop": len(classes[0]), "title_conflicts": conflicts}
        advances[key] = classes[1]

    groups = defaultdict(list)
    root = folder / "vembye"
    for file in sorted(root.rglob("*.ris")):
        if stage_from_filename(file) is not None:
            groups[file.parent.relative_to(root).as_posix()].append(file)
    for name, paths in groups.items():
        completeness = {stage_from_filename(p) for p in paths} == {"0", "1"}
        classes, conflicts, totals = deduplicate(complete_vembye(paths))
        key = f"vembye/{name}"
        entries[key] = {"title": name, "paired_source_files": completeness,
                        "text_provenance": "original stage-specific RIS. Rights review remains pending.",
                        "advance": len(classes[1]), "drop": len(classes[0]), "title_conflicts": conflicts}
        advances[key] = classes[1]

    direct_duplicates = []
    names = sorted(advances)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            a, b = advances[first], advances[second]
            shared = len(a & b)
            if shared >= 5 and shared / min(len(a),len(b)) >= .10:
                direct_duplicates.append({"first": first, "second": second, "shared_advances": shared,
                                          "share_of_smaller": round(shared / min(len(a), len(b)), 3)})
    return entries, direct_duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("synergy_labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t11 = Path(__file__).resolve().parents[1]
    topic = json.loads((t11 / "synergy-topic-screen.json").read_text())
    entries, overlaps = scan(args.downloads, args.synergy_labels, topic)
    viable = {name: value for name, value in entries.items() if min(value["advance"], value["drop"]) >= 30}
    summary = {"paired_text_frame_candidates": len(viable),
               "advances_in_candidates": sum(item["advance"] for item in viable.values()),
               "candidate_counts_by_archive": dict(Counter(name.split("/")[0] for name in viable)),
               "candidate_screen": "30 distinct title-and-abstract records per human class. Counts before "
                                   "scope, licensing, family grouping, prior use and per-study provenance review."}
    args.output.write_text(json.dumps(summary | {"entries": entries, "overlap_flags": overlaps},
                                      indent=2, ensure_ascii=False) + "\n")
    print(summary)
    print("Candidate overlap flags", len(overlaps))


if __name__ == "__main__":
    main()
