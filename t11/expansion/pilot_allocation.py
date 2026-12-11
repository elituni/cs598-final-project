"""Development replay of matched Reviewer 2 audit allocations on frozen votes."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch
from zipfile import ZipFile

T11 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T11))
from clef_replay import MODELS as CLEF_MODELS, SHA256 as CLEF_SHA256, frozen_split, rows
from study import certificate_action, config, digest, write
import certify


def allocations(available, budget):
    """Split equally when possible and reallocate slots that a stratum cannot fill."""
    misses, advances = available
    if min(available) < 0 or not 0 < budget <= sum(available):
        raise ValueError("Audit budget exceeds the Advance frame")
    miss_sample = min(misses, max(budget // 2, budget - advances))
    return miss_sample, budget - miss_sample


def certificate(reference, first, second, ids, pair, label):
    design = {"kind": "reviewer1_stratified", "selected_ids": ids,
              "population": {"Keep": len(reference), "Drop": 0}}
    return certify.certify(reference, first, {r: second[r] for r in ids}, design,
                           config(*pair, label))


def summarize(case, truth):
    dependence = case["independence_on_advances"]
    risk = case["metrics"]["both_drop"]["false_exclusion"]["interval"]
    intervals = (risk, dependence["interval"])
    actual_values = (truth["metrics"]["both_drop"]["false_exclusion"]["estimate"],
                     truth["independence_on_advances"]["estimate"])
    covered = all(i is not None and i[0] - 1e-12 <= actual <= i[1] + 1e-12
                  for i, actual in zip(intervals, actual_values) if actual is not None)
    return {"gap_width": dependence["interval"][1] - dependence["interval"][0]
            if dependence["interval"] is not None else None,
            "gap_action": dependence["status"], "both_cover": covered,
            "decision": certificate_action(case)}


def run_frame(name, ids, votes, model_order, reps, random):
    reference = dict.fromkeys(sorted(ids), "Keep")
    budgets = sorted({max(2, round(len(ids) * fraction)) for fraction in (.25, .5)})
    results = []
    for a, b in combinations(model_order, 2):
        first = {r: votes[a][r] for r in reference}
        second = {r: votes[b][r] for r in reference}
        truth = certificate(reference, first, second, list(reference), (a, b), name)
        expected = summarize(truth, truth)
        groups = Counter(first.values())
        for budget in budgets:
            totals = {}
            k_misses, k_keeps = allocations((groups["D"], groups["K"]), budget)
            for _ in range(reps):
                uniform = random.sample(list(reference), len(reference))
                targeted = ([r for r in uniform if first[r] == "D"][:k_misses]
                            + [r for r in uniform if first[r] == "K"][:k_keeps])
                for arm, sample in (("uniform", uniform[:budget]), ("balanced", targeted)):
                    info = summarize(certificate(reference, first, second, sample, (a, b), name), truth)
                    counters = totals.setdefault(arm, Counter())
                    if info["gap_width"] is not None:
                        counters["cumulative_gap_width"] += info["gap_width"]
                    counters["joint_coverage_count"] += info["both_cover"]
                    counters["correct_decisive_count"] += (
                        info["decision"] == expected["decision"] and expected["decision"] != "abstain")
                    counters["correct_dependence_count"] += (
                        info["gap_action"] == expected["gap_action"] and
                        expected["gap_action"] != "inconclusive")
            results.append({"frame": name, "pair": f"{a}-{b}", "budget": budget, "draws": reps,
                            "r1_misses": groups["D"], "advances": len(reference), "truth": expected,
                            "arms": {arm: dict(counts) for arm, counts in totals.items()}})
    return results


def hosted_frames():
    for name in ("cardiac", "clinical_llm"):
        reference = json.loads((T11 / "data" / name / "reference.json").read_text())
        ids = [r["id"] for r in reference if r["label"] == "Keep"]
        votes = json.loads((T11 / "hosted-output" / f"{name}-votes.json").read_text())
        yield name, ids, votes, "ABCD"


def clef_frames(path):
    if digest(path) != CLEF_SHA256:
        raise ValueError("The vote release differs from the previously pinned archive")
    with ZipFile(path) as archive:
        references, _ = frozen_split(archive)
        votes = defaultdict(lambda: defaultdict(dict))
        for row in rows(archive, "votes"):
            votes[row["review"]][row["alias"]][row["uid"]] = {
                "include": "K", "exclude": "D"}[row["decision"]]
    for name, labels in sorted(references.items()):
        yield f"proxy-{name}", [r for r in labels if labels[r] == "Keep"], votes[name], CLEF_MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vote_release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replicates", type=int, default=80)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("At least one replicate is required")
    seed = 20261211
    random = Random(seed)
    cache = lru_cache(maxsize=40000)(certify.cell_count)
    with patch.object(certify, "cell_count", cache):
        results = [result for frame in [*hosted_frames(), *clef_frames(args.vote_release)]
                   for result in run_frame(*frame, args.replicates, random)]
    write(args.output, {"seed": seed, "comparisons": results,
                        "scope": "Method development only. These reviews and votes have already been examined."})


if __name__ == "__main__":
    main()
