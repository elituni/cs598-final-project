"""Lock disjoint source and fresh target families without looking at target votes."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

from archive_bank import ANCHOR, EXPANSION, archive_records, count_classes, normalize_title
from study import read, write

SOURCE_POOL = (ANCHOR, "vembye/TF", "vembye/Service learning", "vembye/NIPH/Rotator cuff tears")
CANDIDATE_SOURCE = "synergy/Viguie_2020"
SOURCE_ADVANCE = 600
SOURCE_DROP = 120
TARGET_SEED = 311097
TARGET_SIZE = 30


def freeze(candidates, downloads, metadata, labels):
    old = read(EXPANSION / "confirmatory-run/frames.json")
    out = {name: f for name, f in read(candidates)["frames"].items() if name != ANCHOR}
    if set(out) & (set(old["source"]) | set(read(EXPANSION / "confirmatory-run/selection.json")["target_families"])):
        raise ValueError("A previously paired family appeared in the fresh holdout")
    targets = Random(TARGET_SEED).sample(sorted(out), min(TARGET_SIZE, len(out)))
    reserve = sorted(set(out) - set(targets))
    used_titles = {normalize_title(row["title"]) for frame in out.values() for row in frame["inputs"]}
    audit = read(EXPANSION / "bank-feasibility.json")["entries"]
    rng = Random(TARGET_SEED + 1)
    source_records = {}
    analysis_samples = {"single": {}, "four": {}}
    for name in SOURCE_POOL:
        frame = archive_records(name, audit[name], downloads, metadata, labels, {})
        records = {k: r for k, r in frame.pop("records").items() if k not in used_titles}
        counts = count_classes(records)
        quotas = (SOURCE_ADVANCE, SOURCE_DROP)
        new_ids = {k: sha256((name + "\0" + k).encode()).hexdigest()[:20] for k in records}
        draw = []
        for label, quota in zip(("Keep", "Drop"), quotas):
            amount = quota if name == ANCHOR else quota // 4
            group = sorted(k for k, r in records.items() if r["label"] == label)
            draw += rng.sample(group, amount)
        rng.shuffle(draw)
        used_titles.update(draw)
        source_records[name] = frame | {"population_counts": dict(counts),
                                       "inputs": [{"id": new_ids[k]} | records[k] for k in draw]}
        ids_by_class = {label: sorted(new_ids[k] for k in draw if records[k]["label"] == label)
                        for label in ("Keep", "Drop")}
        analysis_samples["four"][name] = [item for label, quota in zip(("Keep", "Drop"), quotas)
                                         for item in rng.sample(ids_by_class[label], quota // 4)]
        if name == ANCHOR:
            analysis_samples["single"][name] = [new_ids[k] for k in draw]
    retrieval = read(downloads / "synergy/retrieval.json")
    frame = archive_records(CANDIDATE_SOURCE, audit[CANDIDATE_SOURCE], downloads, metadata, labels, retrieval)
    records = {k: r for k, r in frame.pop("records").items() if k not in used_titles}
    advances = sorted(k for k, r in records.items() if r["label"] == "Keep")
    drops = sorted(k for k, r in records.items() if r["label"] == "Drop")
    source_records[CANDIDATE_SOURCE] = frame | {"population_counts": dict(count_classes(records)),
        "inputs": [{"id": sha256((CANDIDATE_SOURCE + "\0" + k).encode()).hexdigest()[:20]} | records[k]
                   for k in advances + rng.sample(drops, min(60, len(drops)))]}
    return {"frames": out | source_records, "target_bank": sorted(out), "target_sample": targets,
            "target_reserve": reserve, "source": list(SOURCE_POOL) + [CANDIDATE_SOURCE],
            "source_samples": analysis_samples, "candidate_source": CANDIDATE_SOURCE,
            "target_seed": TARGET_SEED, "candidate_bank_sha256": sha256(candidates.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("candidates", "downloads", "metadata", "labels", "output"):
        parser.add_argument(item, type=Path)
    args = parser.parse_args()
    design = freeze(args.candidates, args.downloads, args.metadata, args.labels)
    write(args.output, design)
    print("Source families", len(design["source"]), "fresh target families", len(design["target_bank"]),
          "random target sample", len(design["target_sample"]))
    for group, keys in (("source", design["source"]), ("target", design["target_sample"])):
        print(group, dict(Counter(row["label"] for name in keys for row in design["frames"][name]["inputs"])))
