"""Secondary transfer check on the frozen CLEF replication-2 vote release."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
from pathlib import Path
from random import Random
from zipfile import ZipFile

from study import (LABELS, certificate_action, config, decision_outcome, decision_summary,
                   digest, srs, weighted_certificate, write)

STAGE = "replication2_clef"
MODELS = ("apihaiku", "apisonnet", "dsflash", "dspro", "gflashlite", "gptluna")
SHA256 = "73db02ddd562aee6e2a0b359a9c85b2369cbf2716576d1f25beea228823c2edb"
SEED = 20261210


def rows(archive, kind):
    name, = [name for name in archive.namelist() if name.endswith(f"/data/{kind}.csv.gz")]
    with gzip.open(archive.open(name), "rt", encoding="utf-8", newline="") as handle:
        yield from (row for row in csv.DictReader(handle) if row["stage"] == STAGE)


def frozen_split(archive):
    labels = defaultdict(dict)
    seen = set()
    for row in rows(archive, "records"):
        if not row["pmid"] or row["pmid"] in seen or row["uid"] in labels[row["review"]]:
            raise ValueError("Replication records must have unique PubMed identifiers and review UIDs")
        seen.add(row["pmid"])
        labels[row["review"]][row["uid"]] = {"1": "Keep", "0": "Drop"}[row["label_title_abstract"]]
    by_class = {name: {label: sorted(uid for uid, y in frame.items() if y == label)
                       for label in LABELS} for name, frame in labels.items()}
    anchor = min(labels, key=lambda name: (-len(by_class[name]["Keep"]), name))
    rng = Random(SEED)
    sources = [anchor, *rng.sample(sorted(labels.keys() - {anchor}), 3)]
    matched = {name: [uid for label in LABELS for uid in rng.sample(by_class[name][label], 5)]
               for name in sources}
    targets = sorted(labels.keys() - set(sources))
    return labels, {"seed": SEED, "single_review": anchor, "multi_reviews": sources,
                    "matched_multi_ids": matched, "targets": targets}


def review_frame(reference, first, second):
    design = {"kind": "paired_srs", "selected_ids": list(reference),
              "population": dict(Counter(reference.values()))}
    return (reference, first, second, design)


def replay(archive_path, out):
    if digest(archive_path) != SHA256:
        raise ValueError("Original CLEF vote archive checksum differs")
    with ZipFile(archive_path) as archive:
        labels, split = frozen_split(archive)
        split["released_counts"] = {name: Counter(ref.values()) for name, ref in labels.items()}
        split["archive_sha256"] = SHA256
        write(out / "split.json", split)
        votes = defaultdict(dict)
        for row in rows(archive, "votes"):
            key = (row["review"], row["alias"])
            if row["alias"] not in MODELS or row["uid"] in votes[key]:
                raise ValueError("Unexpected model or duplicate vote")
            votes[key][row["uid"]] = {"include": "K", "exclude": "D"}[row["decision"]]
    if any(votes[name, model].keys() != reference.keys()
           for name, reference in labels.items() for model in MODELS):
        raise ValueError("Saved votes and CLEF reference frames do not align")

    comparisons = {"single": [], "matched_multi": []}
    for a, b in combinations(MODELS, 2):
        config_pair = config(a, b, "CLEF archived replication-2 subset")
        frames = {name: review_frame(reference, votes[name, a], votes[name, b])
                  for name, reference in labels.items()}
        source_name = split["single_review"]
        single = srs(*frames[source_name], config_pair)
        multi_frames = {name: (*frames[name][:3],
                               frames[name][3] | {"selected_ids": split["matched_multi_ids"][name]})
                        for name in split["multi_reviews"]}
        multi = weighted_certificate(multi_frames, config_pair)
        for target in split["targets"]:
            target_result = srs(*frames[target], config_pair)
            target_action = certificate_action(target_result)
            for arm, source in (("single", single), ("matched_multi", multi)):
                source_action = certificate_action(source)
                comparisons[arm].append({"target": target, "pair": f"{a}-{b}",
                                         "source_action": source_action, "target_action": target_action,
                                         "decision_outcome": decision_outcome(source_action, target_action)})
    summary = {arm: decision_summary(rows) for arm, rows in comparisons.items()}
    write(out / "results.json", {"stage": STAGE, "models": MODELS, "comparisons": comparisons,
                                 "summary": summary,
                                 "matched_minus_single_correct_decisive_share":
                                     summary["matched_multi"]["correct_decisive_share"] -
                                     summary["single"]["correct_decisive_share"],
                                 "scope": ("Historical six-model replay on balanced, reconstructed "
                                           "CLEF subsets. Rates apply to the released records. "
                                           "Held-out reviews were not random draws from a clinical bank.")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    replay(args.archive, args.output)


if __name__ == "__main__":
    main()
