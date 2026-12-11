"""Freeze samples, issue source certificates, and compare held-out findings."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "t9/certification/runs/whole-reviews"
sys.path.insert(0, str(ARCHIVE.parents[1]))
from certify import (CELLS, LABELS, assessed, cell_count, certify, dependence,
                     event_rate, read_rows)

SEED = 20261202
ADVANCE_ALLOCATION = {"lpvr": 25, "ivm": 24, "raynauds": 4, "ssri": 25}
MODELS = ("A", "B", "C", "D")
ARMS = ("single", "matched_multi", "full_multi")
INDEPENDENT = "practically_independent"
UNRESOLVED = "inconclusive"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False, default=float)
        handle.write("\n")


def directory_hashes(folder):
    return {key: digest(folder / key)
            for key in ("design.json", "inputs.json", "instruction.txt", "reference.json")}


def lock_source():
    rng = random.Random(SEED)
    lock = {"seed": SEED, "reviews": {}, "protocol_sha256": digest(ARCHIVE / "protocol.json"),
            "runner_settings_sha256": digest(Path(__file__).with_name("panel.json")),
            "study_sha256": digest(Path(__file__)),
            "runner_sha256": digest(Path(__file__).with_name("hosted.py"))}
    for name, keep_quota in ADVANCE_ALLOCATION.items():
        folder = ARCHIVE / name
        design = read(folder / "design.json")
        reference = read_rows(folder / "reference.json", "label", LABELS)
        ids = design["selected_ids"]
        if set(ids) != reference.keys() or len(ids) != len(reference):
            raise ValueError(f"Source design and labels differ for {name}")
        by_class = {label: sorted(record for record in ids if reference[record] == label)
                    for label in LABELS}
        if len(by_class["Keep"]) != design["population"]["Keep"] or len(by_class["Drop"]) != 36:
            raise ValueError(f"Source archive allocation changed for {name}")
        matched = sorted(rng.sample(by_class["Keep"], keep_quota) +
                         rng.sample(by_class["Drop"], 9))
        lock["reviews"][name] = {"hashes": directory_hashes(folder), "matched_ids": matched,
                                 "scoring_design": design}
    return lock


def srs(reference, first, second, design, config):
    ids = design["selected_ids"]
    return certify(reference, {i: first[i] for i in ids}, {i: second[i] for i in ids},
                   design, config)


def weighted_certificate(reviews, config):
    """Average proportions within class and cover all sampled cells jointly."""
    observations = {}
    populations = {}
    samples = {}
    for name, (reference, first, second, design) in reviews.items():
        observations[name] = {label: Counter() for label in LABELS}
        populations[name] = design["population"]
        for record in design["selected_ids"]:
            observations[name][reference[record]][first[record] + second[record]] += 1
        samples[name] = {label: sum(observations[name][label].values()) for label in LABELS}
    uncertain = sum(samples[name][label] < populations[name][label]
                    for name in reviews for label in LABELS)
    tail = config["alpha"] / (8 * max(1, uncertain))
    strata = {}
    regions = {}
    for label in LABELS:
        strata[label] = {}
        for name, population in populations.items():
            size = population[label]
            if size:
                strata[label][name] = {
                    cell: tuple(Fraction(value, size) for value in cell_count(
                        observations[name][label][cell], size, samples[name][label], tail)[1:])
                    for cell in CELLS}
                # cell_count uses a floating-point expansion for the point estimate.
                for cell, (low, high) in strata[label][name].items():
                    n = samples[name][label]
                    point = Fraction(observations[name][label][cell], n) if n else None
                    strata[label][name][cell] = point, low, high
        regions[label] = {}
        for cell in CELLS:
            components = [stratum[cell] for stratum in strata[label].values()]
            regions[label][cell] = tuple(
                None if None in values else sum(values) / len(components)
                for values in zip(*components)) if components else (0, 0, 0)
    drops = {"reviewer1": {"DK", "DD"}, "reviewer2": {"KD", "DD"}, "both_drop": {"DD"}}
    metrics = {}
    for rule, excluded in drops.items():
        limits = {key: Fraction(str(value)) for key, value in
                  config["rate_limits"].get(rule, {}).items()}
        metrics[rule] = {
            "false_exclusion": assessed(event_rate(excluded, regions["Keep"],
                                                   int(bool(strata["Keep"]))),
                                        limits.get("false_exclusion")),
            "false_advance": assessed(event_rate(set(CELLS) - excluded, regions["Drop"],
                                                 int(bool(strata["Drop"]))),
                                      limits.get("false_advance")),
        }
    gap = dependence(regions["Keep"], "D", config["independence_tolerance"])
    after_miss = gap["after_reviewer1_error"]
    rescue = (None if after_miss["estimate"] is None else 1 - after_miss["estimate"])
    return {"scope": config["scope"], "pair": config["pair"], "confidence": 1 - config["alpha"],
            "component_tail_alpha": tail, "weights": "equal among reviews with that class",
            "stratum_populations": populations, "stratum_sample_sizes": samples,
            "stratum_observed": observations, "stratum_proportion_regions": strata,
            "weighted_proportion_regions": regions, "metrics": metrics,
            "independence_on_advances": gap, "rescue_estimate": rescue,
            "rescue_interval": (None if after_miss["interval"] is None else
                                [1 - value for value in reversed(after_miss["interval"])]),
            "per_review": {name: srs(*review, config) for name, review in reviews.items()}}


def historical_votes(folder):
    first = read_rows(folder / "qwen.jsonl", "verdict", "KD")
    second = {}
    for path in sorted(folder.glob("luna-*.jsonl")):
        if path.stem.count("-") != 1 or "." in path.stem:
            continue
        votes = read_rows(path, "verdict", "KD")
        if votes.keys() & second.keys():
            raise ValueError("Duplicate historical vote")
        second.update(votes)
    return {"Qwen3.5-4B": first, "GPT-6 Luna": second}


def load_review(folder, votes, hashes):
    if directory_hashes(folder) != hashes:
        raise ValueError(f"Review input hash mismatch in {folder}")
    reference = read_rows(folder / "reference.json", "label", LABELS)
    design = read(folder / "design.json")
    for model, rows in votes.items():
        if rows.keys() != reference.keys() or any(vote not in ("K", "D") for vote in rows.values()):
            raise ValueError(f"{model} votes do not match the frozen design in {folder}")
    return reference, votes, design


def config(first, second, scope):
    protocol = read(ARCHIVE / "protocol.json")
    return {key: protocol[key] for key in ("alpha", "independence_tolerance", "rate_limits")} | {
        "scope": scope, "pair": {"reviewer1": first, "reviewer2": second}}


def issue(lock, inputs, models, evidence):
    if lock != lock_source():
        raise ValueError("Source lock does not match protocol, code, settings and archive")
    certificates = {}
    for first, second in combinations(models, 2):
        pair = f"{first}-{second}"
        settings = config(first, second, "T11 source archives")
        matched = {}
        full = {}
        for name, review in lock["reviews"].items():
            reference, votes, design = load_review(ARCHIVE / name, inputs[name], review["hashes"])
            full[name] = (reference, votes[first], votes[second], design)
            matched[name] = (*full[name][:3], design | {"selected_ids": review["matched_ids"]})
        certificates[pair] = {
            "single": srs(*full["lpvr"], settings),
            "matched_multi": weighted_certificate(matched, settings),
            "full_multi": weighted_certificate(full, settings),
        }
    return {"evidence": evidence, "models": models, "pairs": certificates}


def finding_comparison(source, target, independence=False):
    if source == UNRESOLVED or (independence and source != INDEPENDENT):
        return "source_abstention"
    if target == UNRESOLVED:
        return "target_unresolved"
    return "confirmation" if source == target else "contradiction"


def certificate_action(certificate):
    """Apply the two preregistered pilot admission requirements."""
    risk = certificate["metrics"]["both_drop"]["false_exclusion"]["status"]
    gap = certificate["independence_on_advances"]["status"]
    if risk == "fail" or gap in ("meaningful_positive_dependence", "meaningful_negative_dependence"):
        return "reject"
    if risk == "pass" and gap == INDEPENDENT:
        return "admit"
    return "abstain"


def decision_outcome(source, target):
    if source == "abstain":
        return "source_abstention"
    if target == "abstain":
        return "target_unresolved"
    if source == target:
        return f"correct_{source}"
    return f"false_{source}"


def interval_contains(source, target):
    interval, estimate = source["interval"], target["estimate"]
    return None if interval is None or estimate is None else interval[0] <= estimate <= interval[1]


def decision_summary(rows):
    counts = Counter(row["decision_outcome"] for row in rows)
    labels = ("correct_admit", "correct_reject", "false_admit", "false_reject",
              "source_abstention", "target_unresolved")
    denominator = len(rows)
    resolvable = sum(row["target_action"] != "abstain" for row in rows)
    usable_admits = counts["correct_admit"] + counts["false_admit"]
    usable_rejects = counts["correct_reject"] + counts["false_reject"]
    return {"denominator": denominator, "counts": {label: counts[label] for label in labels},
            "correct_decisive_share": (counts["correct_admit"] + counts["correct_reject"]) / denominator,
            "false_admit_share": counts["false_admit"] / denominator,
            "false_reject_share": counts["false_reject"] / denominator,
            "false_admit_among_resolved_admissions": counts["false_admit"] / usable_admits if usable_admits else None,
            "false_reject_among_resolved_rejections": counts["false_reject"] / usable_rejects if usable_rejects else None,
            "resolvable_targets": resolvable,
            "source_target_table": {source: {target: sum(
                row["source_action"] == source and row["target_action"] == target for row in rows)
                for target in ("admit", "reject", "abstain")} for source in ("admit", "reject", "abstain")}}


def evaluate(issued, targets):
    """The same target certificate is evaluated against every source arm."""
    if issued["evidence"] != "hosted" or tuple(issued["models"]) != MODELS or not targets:
        raise ValueError("Held-out analysis requires hosted sources and at least one locked target")
    census = {name: {} for name in targets}
    rows = []
    majority_rows = []
    for name, (reference, votes, design) in targets.items():
        for first, second in combinations(MODELS, 2):
            pair = f"{first}-{second}"
            target = srs(reference, votes[first], votes[second], design, config(first, second, name))
            census[name][pair] = target
            target_status = target["independence_on_advances"]["status"]
            target_action = certificate_action(target)
            per_review = issued["pairs"][pair]["matched_multi"]["per_review"]
            review_actions = Counter(certificate_action(item) for item in per_review.values())
            majority = next((action for action in ("admit", "reject")
                             if review_actions[action] > len(per_review) / 2), "abstain")
            majority_rows.append({"target": name, "pair": pair, "source_action": majority,
                                  "target_action": target_action,
                                  "decision_outcome": decision_outcome(majority, target_action)})
            for arm, source in issued["pairs"][pair].items():
                source_status = source["independence_on_advances"]["status"]
                errors = {}
                source_action = certificate_action(source)
                containment = {"independence_gap": interval_contains(
                    source["independence_on_advances"], target["independence_on_advances"])}
                for rule, metrics in source["metrics"].items():
                    for metric, result in metrics.items():
                        if metric in ("false_advance", "false_exclusion"):
                            target_rate = target["metrics"][rule][metric]
                            containment[f"{rule}.{metric}"] = interval_contains(result, target_rate)
                            if result["limit"] is not None:
                                errors[f"{rule}.{metric}"] = finding_comparison(
                                    result["status"], target_rate["status"])
                rows.append({"target": name, "pair": pair, "arm": arm,
                             "source_status": source_status, "target_status": target_status,
                             "source_action": source_action, "target_action": target_action,
                             "decision_outcome": decision_outcome(source_action, target_action),
                             "target_estimate_inside_source_interval": containment,
                             "independence": finding_comparison(source_status, target_status, True),
                             "all_gap_findings": finding_comparison(source_status, target_status),
                             "rates": errors})
    denominator = len(census) * 6
    summary = {}
    for arm in ARMS:
        results = [row for row in rows if row["arm"] == arm]
        counts = Counter(row["independence"] for row in results)
        counts = {key: counts[key] for key in
                  ("confirmation", "contradiction", "target_unresolved", "source_abstention")}
        summary[arm] = {"denominator": denominator, "counts": counts,
                        "confirmed_share": counts["confirmation"] / denominator,
                        "contradicted_share": counts["contradiction"] / denominator,
                        "source_coverage": 1 - counts["source_abstention"] / denominator,
                        "conclusive_coverage": (counts["confirmation"] + counts["contradiction"])
                        / denominator}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        summary[arm]["decisions"] = decision_summary(arm_rows)
        summary[arm]["all_gap_findings"] = dict(Counter(row["all_gap_findings"] for row in arm_rows))
        summary[arm]["rates"] = {
            metric: dict(Counter(row["rates"][metric] for row in arm_rows))
            for metric in arm_rows[0]["rates"]
        }
    return {"targets": census, "comparisons": rows, "summary": summary,
            "source_majority_matched_budget": {"comparisons": majority_rows,
                                                "summary": decision_summary(majority_rows)},
            "matched_minus_single_correct_decisive_share":
                summary["matched_multi"]["decisions"]["correct_decisive_share"] -
                summary["single"]["decisions"]["correct_decisive_share"],
            "matched_minus_single_confirmed_share":
                summary["matched_multi"]["confirmed_share"] - summary["single"]["confirmed_share"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "dry-run"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("source-lock.json"))
    args = parser.parse_args()
    if args.action == "lock":
        result = lock_source()
    else:
        inputs = {name: historical_votes(ARCHIVE / name) for name in ADVANCE_ALLOCATION}
        result = issue(read(args.lock), inputs, ("Qwen3.5-4B", "GPT-6 Luna"), "historical_source_only")
        result["historical_vote_sha256"] = {
            name: {file.name: digest(file) for file in sorted((ARCHIVE / name).glob("*.jsonl"))
                   if file.name == "qwen.jsonl" or
                   (file.name.startswith("luna-") and file.name.count(".") == 1)}
            for name in inputs}
    write(args.output, result)


if __name__ == "__main__":
    main()
