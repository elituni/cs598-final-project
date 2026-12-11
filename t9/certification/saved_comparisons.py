"""Replay screening comparisons on the frozen Task T10 reports."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import exp, log
from pathlib import Path
import re

from certify import LABELS, cell_count, read_rows


TOPICS = ("lpvr", "ivm", "raynauds", "ssri")
POLICIES = (
    "qwen", "luna", "luna_confidence", "agreement", "agreement_confidence",
    "agreement_quote", "confidence_quote", "explicit_pair", "explicit_luna",
)
RANKS = range(101)
# The four review protocols require primary human comparative studies.
# Match the same type in the title and in the supplied verbatim quote.
DESIGNS = re.compile(
    r"\b(case report|case series|systematic review|meta[- ]analysis|study protocol|"
    r"molecular docking|in vitro)\b", re.IGNORECASE,
)
MAJORITY_STATUSES = {"meaningful_positive_dependence", "meaningful_negative_dependence",
                     "practically_independent", "inconclusive"}


def read_records(paths):
    records = {}
    for path in paths:
        content = path.read_text()
        rows = (json.loads(content) if path.suffix == ".json" else
                (json.loads(line) for line in content.splitlines() if line.strip()))
        for row in rows:
            key = row["id"]
            if key in records:
                raise ValueError(f"Duplicate row {key} in {path}")
            records[key] = row
    return records


def evidence_types(text):
    return {match.lower().replace("-", " ") for match in DESIGNS.findall(text)}


def score_policies(item, qwen, luna, calibration, cutoff):
    qwen_drop = qwen["verdict"] == "D"
    luna_drop = luna["verdict"] == "D"
    pair = qwen_drop and luna_drop
    qwen_score = round(100 * qwen["label_probabilities"]["D"])
    confidence = luna["confidence"]
    probability = min(confidence / 100, 0.995)
    adjusted = 1 / (1 + exp(-calibration["intercept"]
                             - calibration["slope"] * log(probability / (1 - probability))))
    confident = adjusted >= cutoff
    quote = luna.get("quote", "").strip()
    quoted = bool(luna.get("criterion", "").strip() and quote and quote in item["abstract"])
    explicit = quoted and bool(evidence_types(item["title"]) & evidence_types(quote))
    eligible = (qwen_drop, luna_drop, luna_drop and confident, pair, pair and confident,
                pair and quoted, pair and confident and quoted, pair and explicit,
                luna_drop and explicit)
    scores = (qwen_score, confidence, confidence, qwen_score, qwen_score, qwen_score,
              qwen_score, qwen_score, confidence)
    return {key: score if allowed else None for key, allowed, score in zip(POLICIES, eligible, scores)}


def summarize(probabilities, labels, population, samples):
    excluded = {label: sum(probabilities[key] for key in labels if labels[key] == label)
                for label in LABELS}
    false_exclusion = excluded["Keep"] / samples["Keep"]
    false_advance = 1 - excluded["Drop"] / samples["Drop"]
    workload = sum(excluded[label] * population[label] / samples[label]
                   for label in LABELS) / sum(population.values())
    return {"scored_excluded": {label: float(value) for label, value in excluded.items()},
            "false_exclusion": float(false_exclusion), "false_advance": float(false_advance),
            "archive_fraction_excluded": float(workload)}


def score_prefixes(scores, labels, population, samples):
    """List attainable workloads above each observed score, from no exclusions to all."""
    score_weights = Counter()
    for key, score in scores.items():
        if score is not None:
            label = labels[key]
            score_weights[score] += Fraction(population[label], samples[label])
    prefixes = [(max(RANKS) + 1, Fraction(0))]
    for score in sorted(score_weights, reverse=True):
        prefixes.append((score, prefixes[-1][1] + score_weights[score]))
    return prefixes


def match_workload(prefixes, expected_count):
    """Return a mixture of two thresholds, or None when the workload is unreachable."""
    if expected_count < 0:
        raise ValueError("Workload cannot be negative")
    if expected_count == 0:
        return [(prefixes[0][0], Fraction(1))]
    for (before, low), (after, high) in zip(prefixes, prefixes[1:]):
        if expected_count <= high:
            share = (expected_count - low) / (high - low)
            return [(before, 1 - share), (after, share)] if share < 1 else [(after, share)]
    return None


def probabilities_at(scores, thresholds):
    return {key: sum(weight for threshold, weight in thresholds
                     if score is not None and score >= threshold)
            for key, score in scores.items()}


def paired_difference(scores, baseline, thresholds, baseline_thresholds, labels, population,
                      samples, tail_alpha):
    """Use paired discordances and project simultaneous integer-prefix bounds."""
    by_label = {}
    for label in LABELS:
        keys = [key for key in labels if labels[key] == label]
        estimate = low = high = 0
        for threshold, weight in thresholds:
            for other_threshold, other_weight in baseline_thresholds:
                factor = weight * other_weight
                positive = negative = 0
                for key in keys:
                    policy_drop = scores[key] is not None and scores[key] >= threshold
                    base_drop = baseline[key] is not None and baseline[key] >= other_threshold
                    positive += policy_drop and not base_drop
                    negative += base_drop and not policy_drop
                _, p_low, p_high = cell_count(positive, population[label], samples[label], tail_alpha)
                _, n_low, n_high = cell_count(negative, population[label], samples[label], tail_alpha)
                estimate += factor * Fraction((positive - negative) * population[label], samples[label])
                low += factor * (p_low - n_high)
                high += factor * (p_high - n_low)
        by_label[label] = [float(value / population[label]) for value in (estimate, low, high)]
    fe, fe_low, fe_high = by_label["Keep"]
    drop, drop_low, drop_high = by_label["Drop"]
    return {"false_exclusion": {"difference": fe, "interval": [fe_low, fe_high]},
            "false_advance": {"difference": -drop, "interval": [-drop_high, -drop_low]}}


def review_comparisons(directory, calibration, cutoff):
    load_path = lambda name: directory / name
    paths = sorted(directory.glob("luna-??.jsonl"))
    labels = read_rows(load_path("reference.json"), "label", LABELS)
    items = read_records([load_path("inputs.json")])
    qwen = read_records([load_path("qwen.jsonl")])
    luna = read_records(paths)
    design = json.loads(load_path("design.json").read_text())
    population = design["population"]
    samples = Counter(labels.values())
    if not (labels.keys() == items.keys() == qwen.keys() == luna.keys()
            == set(design["selected_ids"]) and design["kind"] == "paired_srs"
            and samples["Keep"] == population["Keep"] and 0 < samples["Drop"] <= population["Drop"]):
        raise ValueError(f"Expected the locked sample and a census of Advances in {directory}")

    by_policy = {policy: {} for policy in POLICIES}
    for key in labels:
        for policy, rank in score_policies(items[key], qwen[key], luna[key], calibration, cutoff).items():
            by_policy[policy][key] = rank
    max_threshold = [(min(RANKS), Fraction(1))]
    # Two discordant cells, two tails. Matched cutoffs are chosen using the
    # sample, so protect the whole integer grid per comparator and review.
    fixed_alpha = 0.05 / 4
    matched_alpha = fixed_alpha / (len(RANKS) + 1) ** 2
    fixed = {}
    for policy, scores in by_policy.items():
        row = summarize(probabilities_at(scores, max_threshold), labels, population, samples)
        if policy != "agreement":
            row["paired_vs_agreement"] = paired_difference(
                scores, by_policy["agreement"], max_threshold, max_threshold,
                labels, population, samples, fixed_alpha,
            )
        fixed[policy] = row
    prefixes = {policy: score_prefixes(scores, labels, population, samples)
                for policy, scores in by_policy.items()}

    def at_workload(percent):
        target = Fraction(percent, 100) * sum(population.values())
        cuts = {policy: match_workload(options, target) for policy, options in prefixes.items()}
        result = {}
        for policy, scores in by_policy.items():
            levels = cuts[policy]
            if levels is None:
                result[policy] = None
                continue
            row = summarize(probabilities_at(scores, levels), labels, population, samples)
            row["thresholds"] = [[threshold, float(weight)] for threshold, weight in levels]
            if percent == 5 and policy != "agreement" and cuts["agreement"] is not None:
                row["paired_vs_agreement"] = paired_difference(
                    scores, by_policy["agreement"], levels, cuts["agreement"],
                    labels, population, samples, matched_alpha,
                )
            result[policy] = row
        return result

    files = [load_path(name) for name in ("inputs.json", "qwen.jsonl", "reference.json", "design.json")]
    return {"population": population, "sample": dict(samples), "fixed": fixed,
            "matched_workload_percent": {percent: at_workload(percent) for percent in range(1, 21)},
            "file_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in files + paths}}


def source_majority(certificates):
    """Descriptive leave-one-review-out vote over the three other archives."""
    status = {topic: cert["independence_on_advances"]["status"] for topic, cert in certificates.items()}
    if set(status.values()) - MAJORITY_STATUSES:
        raise ValueError("Unknown independence category")
    targets = {}
    for target, finding in status.items():
        source_votes = {topic: vote for topic, vote in status.items() if topic != target}
        counts = Counter(vote for vote in source_votes.values() if vote != "inconclusive")
        prediction = next((vote for vote, count in counts.items() if count >= 2), "inconclusive")
        largest_other = max(source_votes, key=lambda topic: certificates[topic]["population"]["Keep"])
        single = source_votes[largest_other]

        def assess(call):
            if call == "inconclusive":
                return "no_source_call"
            if finding == "inconclusive":
                return "target_unresolved"
            return "confirmed" if call == finding else "contradicted"

        targets[target] = {"source_votes": source_votes, "target_finding": finding,
                           "majority": {"prediction": prediction, "outcome": assess(prediction)},
                           "single_largest": {"source": largest_other, "prediction": single,
                                              "outcome": assess(single)}}
    tallies = {policy: dict(Counter(row[policy]["outcome"] for row in targets.values()))
               for policy in ("majority", "single_largest")}
    majority_calls = len(targets) - tallies["majority"].get("no_source_call", 0)
    single_calls = len(targets) - tallies["single_largest"].get("no_source_call", 0)
    call_probability = min(Fraction(majority_calls, single_calls), 1) if single_calls else 0
    return {"targets": targets, "counts": tallies, "single_largest_at_majority_coverage": {
        "call_probability": float(call_probability),
        "expected_calls": float(single_calls * call_probability),
        "expected_confirmed": float(tallies["single_largest"].get("confirmed", 0) * call_probability),
        "expected_contradicted": float(tallies["single_largest"].get("contradicted", 0) * call_probability),
        "expected_target_unresolved": float(tallies["single_largest"].get("target_unresolved", 0)
                                            * call_probability),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--wilson", type=Path, required=True, help="Saved T9 Wilson certificate")
    parser.add_argument("--development", type=Path, required=True, help="Saved Wilson A100 comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    historical = json.loads(args.wilson.read_text())
    development = json.loads(args.development.read_text())
    calibration, cutoff = historical["luna_calibration"], historical["t8_cutoff"]
    reviews = {topic: review_comparisons(args.run / topic, calibration, cutoff) for topic in TOPICS}
    certificates = {topic: json.loads(
        (args.run / ("source-certificate.json" if topic == "lpvr" else f"{topic}-certificate.json"))
        .read_text()) for topic in TOPICS}
    result = {
        "scope": "Task T10 retrospective replay of frozen screening outputs",
        "method": {
            "workload": "Expected fraction excluded, weighted by population/sample in each expert class.",
            "fixed_thresholds": "Native Qwen argmax and Luna Drop. Confidence uses the historical Wilson "
            "map and cutoff. Quote requires verbatim abstract text and a nonblank criterion. The narrow "
            "evidence proxy also requires the same excluded study-type cue in title and quote.",
            "rank": "Paired and Qwen policies use rounded Qwen D-token score on a 0–100 grid. Luna-only "
            "policies use reported integer confidence. Eligible records tied at the boundary are "
            "retained with equal exclusion probability. A null row cannot reach the workload.",
            "interval": "Paired differences versus agreement. Conservative 95% finite-archive "
            "bounds, per review and comparator. At 5% matched workload the intervals protect all "
            "integer threshold pairs. The matched workload is an estimate on sampled Drops.",
            "majority": "Strict majority of three other archives, with unresolved sources abstaining. "
            "Single-source comparator uses the other review with most eligible Advances. Its matched "
            "coverage rate keeps each of its calls with the same probability.",
        },
        "wilson": {"sha256": sha256(args.wilson.read_bytes()).hexdigest(), "calibration": calibration,
                   "cutoff": cutoff, "qwen_drop_threshold": historical["qwen_drop_threshold"],
                   "fixed": historical["policies"]},
        "wilson_development": {"sha256": sha256(args.development.read_bytes()).hexdigest(),
                               "scope": development["scope"], "threshold": development["threshold"],
                               "native_9b": development["qwen9b"]["policies"]["r1_native"],
                               "native_27b": development["qwen27b"]["policies"]["r1_native"]},
        "reviews": reviews,
        "source_majority_replay": source_majority(certificates),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
