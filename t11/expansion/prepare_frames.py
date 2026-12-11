"""Prepare and lock eligible original first-stage review frames before querying reviewers."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from source_inventory import normalize_title, ris_records
from bank_feasibility import stage_from_filename

HERE = Path(__file__).resolve().parent
T11 = HERE.parent
SEED = 20261211
MIN_PER_CLASS = 30
MAX_ADVANCE = 120
MAX_DROP = 40
REJECT_VEMBYE = {"school reviews", "NIPH/Womens health", "12-step", "Adult child ratio qualitative"}


def eligible_records(rows):
    grouped = defaultdict(list)
    for y, title, abstract in rows:
        key = normalize_title(title)
        if key and isinstance(abstract, str) and abstract.strip():
            grouped[key].append((y, " ".join(title.split()), " ".join(abstract.split())))
    records = {}
    for key, items in grouped.items():
        if len({i[0] for i in items}) == 1:
            label, title, abstract = max(items, key=lambda x: (len(x[2]), x[1], x[2]))
            if len(title) <= 500 and len(abstract) <= 12000:
                records[key] = {"label": "Keep" if label == "1" else "Drop",
                                "title": title, "abstract": abstract}
    return records


def abstract_from_index(index):
    positions = {}
    for word, tokens in index.items():
        for i in tokens:
            if i in positions and positions[i] != word:
                return ""
            positions[i] = word
    return " ".join(positions[i] for i in sorted(positions))


def synergy_rows(archives, label_path):
    with label_path.open(encoding="utf-8-sig", newline="") as f:
        labels = {r["openalex_id"].lower(): r["label_abstract_included"] for r in csv.DictReader(f)
                  if r["openalex_id"]}
    for path in archives:
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if not member.endswith(".json"):
                    continue
                for work in json.loads(archive.read(member)):
                    y = labels.get((work.get("id") or "").lower())
                    index = work.get("abstract_inverted_index")
                    if (y in ("0", "1") and work.get("title") and index
                            and (work.get("open_access") or {}).get("is_oa")):
                        yield y, work["title"], abstract_from_index(index)


def vembye_rows(paths):
    for path in paths:
        y = stage_from_filename(path)
        if y is None:
            continue
        for row in ris_records(path.read_bytes()):
            title = row.get("TI") or row.get("T1") or row.get("CT")
            abstract = row.get("AB") or row.get("N2")
            if title and abstract:
                yield y, title, abstract


def count_classes(records):
    return Counter(row["label"] for row in records.values())


def enough(records):
    return all(count_classes(records)[label] >= MIN_PER_CLASS for label in ("Keep", "Drop"))


def old_titles():
    prior = [T11 / "data" / r / "inputs.json" for r in ("cardiac", "clinical_llm")]
    root = T11.parent / "t9/certification/runs/whole-reviews"
    prior.extend(root / r / "inputs.json" for r in ("ivm", "lpvr", "raynauds", "ssri"))
    return {normalize_title(row["title"]) for path in prior for row in json.loads(path.read_text())}


def synergy_domain(name, title, original_topic):
    if original_topic in ("intervention_topic_candidate", "borderline_scope") and name != "Walker_2018":
        return "health"
    if name in {"Zanframundo_2022", "Burska_2023", "Boersma-van_Dam_2024", "Dolinska_2022",
                "Maciel_2024", "Brons_2024", "Monschau_2025", "van_Hoorn_2020",
                "van_de_Schoot_2025", "van_der_Valk_2021", "Sanchez-Gomez_2024"}:
        return "health"
    if name in {"Walker_2018", "Viguie_2020", "Harms_2024", "Kapuka_2021", "Mejean_2024",
                "Moran_2020", "Tumkaya_2018"}:
        return "environment and life sciences"
    if name in {"Ali_2024", "Abgaz_2023", "Chakraborty_2023", "Chueca_2023",
                "Lewowski_2021", "Zakeri-Nasrabadi_2023a", "Zakeri-Nasrabadi_2023b",
                "Sanchez-Acedo_2023", "Deckers_2022", "Quevedo_2023"}:
        return "technology and society"
    return "education and social policy"


def load_frames(downloads, labels, metadata):
    bank = json.loads((HERE / "bank-feasibility.json").read_text())
    retrieval = json.loads((downloads / "synergy/retrieval.json").read_text())
    vembye_criteria = json.loads((HERE / "vembye-criteria.json").read_text())
    seen_development = old_titles()
    frames = {}
    rejected = {}
    for key, candidate in bank["entries"].items():
        archive, name = key.split("/", 1)
        if min(candidate["advance"], candidate["drop"]) < MIN_PER_CLASS or name == "Appenzeller-Herzog_2019":
            continue
        if archive == "synergy":
            meta = json.loads((metadata / name / "metadata.json").read_text())["publication"]
            source = candidate["doi"]
            criteria = meta.get("eligibility_criteria", "").strip()
            title = candidate["title"]
            domain = synergy_domain(name, title, candidate["topic_screen"])
            paths = [downloads / "synergy" / path for path, state in retrieval.items()
                     if path.split("/", 1)[0] == name and state == "verified"]
            records = eligible_records(synergy_rows(paths, labels / name / "labels.csv"))
        else:
            if name in REJECT_VEMBYE or name not in vembye_criteria:
                continue
            domain, source, criteria = vembye_criteria[name]
            title = name
            paths = sorted((downloads / "vembye" / name).glob("*.ris"))
            records = eligible_records(vembye_rows(paths))
        if not criteria or not enough(records):
            rejected[key] = "insufficient intact text or published criteria"
            continue
        records = {r: row for r, row in records.items() if r not in seen_development}
        frames[key] = {"title": title, "criteria_source": source, "criteria": criteria,
                       "domain": domain, "records": records}
    for flag in bank["overlap_flags"]:
        a, b = flag["first"], flag["second"]
        if a in frames and b in frames:
            ranking = sorted((a, b), key=lambda name: (-count_classes(frames[name]["records"])["Keep"], name))
            keep, remove = ranking
            rejected[remove] = f"one linked family with {keep}"
            del frames[remove]
    # Prevent reuse of a record across distinct review families rather than treating it as fresh evidence.
    common = Counter(r for frame in frames.values() for r in frame["records"])
    unique = {k: {r: record for r, record in v["records"].items() if common[r] == 1} for k, v in frames.items()}
    for key, records in unique.items():
        if enough(records):
            frames[key]["records"] = records
        else:
            rejected[key] = "insufficient unique remaining title-and-abstract records after cross-role deduplication"
            del frames[key]
    return frames, rejected


def prepare(frames, rejected):
    rng = Random(SEED)
    keys = sorted(frames)
    anchor = min(keys, key=lambda key: (-count_classes(frames[key]["records"])["Keep"], key))
    other_sources = rng.sample([key for key in keys if key != anchor], 3)
    sources = [anchor, *other_sources]
    locked = {}
    for name in keys:
        frame = frames[name]
        records = frame["records"]
        selected = []
        for label, cap in (("Keep", MAX_ADVANCE), ("Drop", MAX_DROP)):
            class_keys = sorted(key for key, r in records.items() if r["label"] == label)
            for key in rng.sample(class_keys, min(len(class_keys), cap)):
                rid = sha256((name + "\0" + key).encode()).hexdigest()[:20]
                selected.append({"id": rid} | records[key])
        rng.shuffle(selected)
        locked[name] = {k: v for k, v in frame.items() if k != "records"} | {
            "population_counts": dict(count_classes(records)), "inputs": selected}
    return {"seed": SEED, "source": sources, "target_bank": sorted(set(keys)-set(sources)),
            "rejected": rejected, "frames": locked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("synergy_labels", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True)
    manifest = prepare(*load_frames(args.downloads, args.synergy_labels, args.metadata))
    if len(manifest["target_bank"]) < 35:
        raise ValueError("The proposed finite-bank analysis needs at least 35 candidate target families")
    payload = (json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n").encode()
    (args.directory / "frames.json").write_bytes(payload)
    print("SHA256", sha256(payload).hexdigest())
    print("Source", manifest["source"], "target bank", len(manifest["target_bank"]))
    print("Target domain counts", dict(Counter(manifest["frames"][name]["domain"] for name in manifest["target_bank"])))
    print("Total locked model inputs", sum(len(frame["inputs"]) for frame in manifest["frames"].values()))


if __name__ == "__main__":
    main()
