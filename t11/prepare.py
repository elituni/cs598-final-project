"""Prepare the first-stage Guo pilot targets and separate CDSS development packets."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from pathlib import Path
import random
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from study import ARCHIVE, ADVANCE_ALLOCATION, LABELS, SEED, digest, directory_hashes, read, write
from prepare_reviews import normalize_title

GUO = "https://doi.org/10.17632/np79tmhkh5.1"
GUO_CRITERIA = "https://www.jmir.org/2024/1/e48996#app1"
CDSS = "https://github.com/med-data-tools/title-abstract-screening-ai"
TARGETS = {
    "cardiac": ("/data/noa.csv", "title", "abstract", "tag",
                "Comparative efficacy of adjuvant non-opioid analgesia"),
    "clinical_llm": ("/yejean_results/llm_clin_rev_data.csv", "Title", "Abstract", "Tags",
                     "Assessing the research landscape and utility of LLMs"),
}
TRIAL_ID = re.compile(r"\bNCT\s?\d{8}\b", re.I)
DEVELOPMENT_CRITERIA = (
    "Screen for original studies relevant to physician-facing clinical decision support systems "
    "in human radiation oncology. Exclude review articles and tools outside radiation oncology "
    "or designed only for patients or non-physician users."
)


def csv_rows(zip_file, suffix):
    name, = [name for name in zip_file.namelist() if name.endswith(suffix)]
    with zip_file.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))


def criteria_table(path):
    with ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    result = {}
    for row in root.findall(".//{*}tr"):
        cells = []
        for cell in row.findall("./{*}tc"):
            lines = ["".join(t.text or "" for t in p.findall(".//{*}t")).strip()
                     for p in cell.findall(".//{*}p")]
            cells.append("\n".join(line for line in lines if line))
        if len(cells) == 2:
            result[cells[0]] = cells[1]
    return result


def trial_ids(title, abstract):
    return {match.upper().replace(" ", "") for match in TRIAL_ID.findall(title + "\n" + abstract)}


def prepare_development(path, out, avoid_titles, avoid_trials):
    with path.open(encoding="cp1252", newline="") as source:
        rows = list(csv.DictReader(source, delimiter=";"))
    candidates = {}
    for row in rows:
        title, abstract = row["Title"].strip(), row["Abstract"].strip()
        normalized = normalize_title(title)
        if (normalized and abstract and normalized not in avoid_titles and
                not trial_ids(title, abstract) & avoid_trials):
            candidates.setdefault(normalized, make_input("cdss", title, abstract))
    chosen = random.Random(f"{SEED}/cdss").sample(sorted(candidates), 40)
    write(out / "development.json", {
        "criteria": DEVELOPMENT_CRITERIA, "source": CDSS, "csv_sha256": digest(path),
        "inputs": [candidates[key] for key in chosen],
    })


def make_input(topic, title, abstract):
    record = sha256(f"{topic}\n{title}\n{abstract}".encode()).hexdigest()[:20]
    return {"id": record, "title": title, "abstract": abstract}


def prepare(guo, criteria, cdss, out):
    targets = defaultdict(list)
    with ZipFile(guo) as archive:
        source_texts = [(row["title"], row["abstract"]) for topic in ADVANCE_ALLOCATION
                        for row in csv_rows(archive, f"/data/{topic}.csv")]
        source_texts.extend((row["title"], row["abstract"]) for topic in ADVANCE_ALLOCATION
                            for row in read(ARCHIVE / topic / "inputs.json"))
        for topic, (path, title, abstract, label, _) in TARGETS.items():
            for row in csv_rows(archive, path):
                targets[topic].append((row[title].strip(), row[abstract].strip(),
                                       {"included": "Keep", "excluded": "Drop"}[row[label].lower()]))
    titles = {normalize_title(title) for title, _ in source_texts if title}
    trials = set().union(*(trial_ids(title, abstract) for title, abstract in source_texts))
    title_topics = defaultdict(list)
    trial_topics = defaultdict(set)
    for topic, rows in targets.items():
        for index, (title, abstract, _) in enumerate(rows):
            if title:
                title_topics[normalize_title(title)].append((topic, index))
            for trial in trial_ids(title, abstract):
                trial_topics[trial].add(topic)
    selected_count = 0
    lock = {"seed": SEED, "reviews": {}, "guo_archive_sha256": digest(guo),
            "criteria_appendix_sha256": digest(criteria), "preparation_sha256": digest(Path(__file__))}
    published_criteria = criteria_table(criteria)
    for topic, rows in targets.items():
        quota = 400
        eligible = {label: [] for label in LABELS}
        excluded = {label: Counter() for label in LABELS}
        for index, (title, abstract, label) in enumerate(rows):
            key = normalize_title(title)
            registry = trial_ids(title, abstract)
            if not key or not abstract or abstract.casefold() in {"nan", "n/a", "no abstract"}:
                reason = "missing_text"
            elif key in titles or registry & trials:
                reason = "linked_source"
            elif len({name for name, _ in title_topics[key]}) > 1 or any(
                    len(trial_topics[trial]) > 1 for trial in registry):
                reason = "linked_other_target"
            elif len({rows[i][2] for _, i in title_topics[key]}) > 1:
                reason = "conflicting_title"
            elif index != max((i for _, i in title_topics[key]),
                              key=lambda i: (len(rows[i][1]), -i)):
                reason = "duplicate_title"
            else:
                eligible[label].append(make_input(topic, title, abstract))
                continue
            excluded[label][reason] += 1
        pop = {label: len(eligible[label]) for label in LABELS}
        rng = random.Random(f"{SEED}/{topic}")
        sample = [(item, "Keep") for item in eligible["Keep"]]
        sample += [(item, "Drop") for item in rng.sample(eligible["Drop"], min(quota, pop["Drop"]))]
        rng.shuffle(sample)
        selected_count += len(sample)
        folder = out / topic
        folder.mkdir()
        write(folder / "inputs.json", [item for item, _ in sample])
        write(folder / "reference.json", [{"id": item["id"], "label": label} for item, label in sample])
        write(folder / "design.json", {"kind": "paired_srs", "population": pop,
                                      "selected_ids": [item["id"] for item, _ in sample]})
        heading, = [key for key in published_criteria if key.startswith(TARGETS[topic][-1])]
        (folder / "instruction.txt").write_text(f"Review: {heading}\n{published_criteria[heading]}\n")
        lock["reviews"][topic] = {"hashes": directory_hashes(folder), "drop_quota": quota,
                                  "original": Counter(row[2] for row in rows),
                                  "filtered": excluded, "population": pop, "archive": GUO,
                                  "criteria_source": GUO_CRITERIA}
    lock["planned_target_records_per_model"] = selected_count
    write(out / "targets-lock.json", lock)
    prepare_development(cdss, out, titles | title_topics.keys(), trials | trial_topics.keys())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guo", "criteria", "cdss", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    prepare(args.guo, args.criteria, args.cdss, args.out)


if __name__ == "__main__":
    main()
