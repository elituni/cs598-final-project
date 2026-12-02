"""Replay Task 10 on the frozen expert labels and Qwen and Luna votes."""

import argparse
from collections import Counter
from pathlib import Path
import random
from statistics import mean
from tempfile import mkdtemp

from .comparisons import compare_policies
from .core import LABELS, certify
from .inputs import digest, read_json, read_votes, write_json


DATA = Path(__file__).resolve().parent.parent / "data"
REVIEW_NAMES = {
    "lpvr": "Lopinavir–ritonavir",
    "ivm": "Ivermectin",
    "raynauds": "Raynaud acupuncture",
    "ssri": "SSRIs",
}


def predictions(folder):
    rows = read_votes(folder / "votes.jsonl")
    reference = {key: row["label"] for key, row in rows.items()}
    first = {key: row["qwen"] for key, row in rows.items()}
    second = {key: row["luna"] for key, row in rows.items()}
    files = ("design.json", "scope.json", "votes.jsonl", "recorded-effort.json")
    hashes = {name: digest(folder / name) for name in files}
    return reference, first, second, hashes, read_json(folder / "recorded-effort.json")


def issue(folder, protocol):
    reference, first, second, hashes, effort = predictions(folder)
    configuration = dict(protocol, scope=read_json(folder / "scope.json"))
    certificate = certify(reference, first, second, read_json(folder / "design.json"), configuration)
    return dict(certificate, artifact_sha256=hashes, effort=effort)


def findings(certificate):
    findings = {"independence": certificate["independence_on_advances"]["status"]}
    for name, rates in certificate["metrics"].items():
        for measure in ("false_exclusion", "false_advance"):
            if rates[measure]["status"] != "descriptive":
                findings[f"{name}.{measure}"] = rates[measure]["status"]
    return findings


def compare(source, targets):
    if any(target["pair"] != source["pair"] or target["scope"]["review"] == source["scope"]["review"]
           for target in targets):
        raise ValueError("Transfer requires the same frozen pair and a separate review")
    source_findings = findings(source)
    source_joint = source["joint_false_exclusion_on_advances"]
    rows = []
    for target in targets:
        observed = findings(target)
        comparison = {}
        for name, value in source_findings.items():
            actual = observed[name]
            if value == "inconclusive":
                outcome = "no_conclusive_source_claim"
            elif actual == "inconclusive":
                outcome = "unresolved_target"
            else:
                outcome = "confirmed" if actual == value else "contradicted"
            comparison[name] = {"source": value, "target": actual, "outcome": outcome}
        policy_status = observed["both_drop.false_exclusion"]
        target_joint = target["joint_false_exclusion_on_advances"]["observed_rate_estimate"]
        joint_errors = {"target_observed": target_joint}
        for name, field in (("source_paired", "observed_rate_estimate"),
                            ("source_marginals_assuming_independence", "expected_at_independence")):
            predicted = source_joint[field]
            joint_errors[name] = {"prediction": predicted, "absolute_error": abs(predicted - target_joint)
                                  if predicted is not None and target_joint is not None else None}
        rows.append({"target": target["scope"]["review"], "findings": comparison,
                     "joint_miss_rate_predictions": joint_errors,
                     "target_policy_error_check": policy_status,
                     "target_policy_exclusion_fraction": target["metrics"]["both_drop"]["archive_fraction_excluded"],
                     "simulation_runs_pair": {"no_certifier": True,
                         "use_when_source_policy_has_passed": source_findings["both_drop.false_exclusion"] == "pass",
                         "use_when_source_policy_and_equivalence_have_passed":
                             source_findings["both_drop.false_exclusion"] == "pass" and
                             source_findings["independence"] == "practically_independent"}})
    aggregate = {}
    for rule in rows[0]["simulation_runs_pair"]:
        counts = Counter(row["target_policy_error_check"] for row in rows if row["simulation_runs_pair"][rule])
        aggregate[rule] = {"episodes": len(rows), "uses_pair": sum(counts.values()),
            "uses_pair_on_supported_target": counts["pass"], "uses_pair_on_failed_target": counts["fail"],
            "uses_pair_on_unresolved_target": counts["inconclusive"],
            "declines_supported_targets": sum(row["target_policy_error_check"] == "pass"
                and not row["simulation_runs_pair"][rule] for row in rows)}
    return {"source": source["scope"]["review"], "episodes": rows,
            "hypothetical_workflow_comparison": aggregate,
            "transfer_inference": "Descriptive whole-review results from a shared source certificate."}


def stratified_draw(groups, budget, rng, prioritize):
    first, second = groups
    if not first or not second:
        return rng.sample(first + second, budget)
    desired = min(len(first), budget - 1) if prioritize else round(budget * len(first) / (len(first) + len(second)))
    count1 = max(1, budget - len(second), min(len(first), budget - 1, desired))
    return rng.sample(first, count1) + rng.sample(second, budget - count1)


def iteration(folder, protocol):
    reference, first, second, hashes, _ = predictions(folder)
    rng = random.Random(protocol["iteration_budget"]["seed"])
    labels = {label: [key for key in reference if reference[key] == label] for label in LABELS}
    groups = {label: ([key for key in keys if first[key] == "D"],
                      [key for key in keys if first[key] == "K"]) for label, keys in labels.items()}
    population = {label: len(keys) for label, keys in labels.items()}
    budgets = dict(zip(LABELS, (protocol["iteration_budget"]["expert_advances"],
                               protocol["iteration_budget"]["expert_drops"])))
    configuration = dict(protocol, scope=read_json(folder / "scope.json"))
    if any(budgets[label] < 2 or budgets[label] > population[label] for label in LABELS):
        raise ValueError("The registered iteration budget does not fit the scored replay frame")

    def evaluate(selected, kind):
        first_evidence = {key: first[key] for key in selected} if kind == "paired_srs" else first
        design = {"kind": kind, "population": population, "selected_ids": selected}
        return certify(reference, first_evidence, {key: second[key] for key in selected},
                       design, configuration)

    census = evaluate(list(reference), "paired_srs")
    count = protocol["iteration_budget"]["replicates"]
    summaries = {}
    for kind in ("paired_srs", "reviewer1_stratified"):
        widths, misses, conclusive = [], [], []
        for _ in range(count):
            if kind == "paired_srs":
                selected = [key for label in LABELS for key in rng.sample(labels[label], budgets[label])]
            else:
                selected = [key for label in LABELS for key in stratified_draw(
                    groups[label], budgets[label], rng, prioritize=label == "Keep")]
            certificate = evaluate(selected, kind)
            gap = certificate["independence_on_advances"]
            if gap["interval"] is not None:
                widths.append(gap["interval"][1] - gap["interval"][0])
            misses.append(certificate["rescue"]["observed_reviewer1_misses"])
            conclusive.append(gap["status"])
        summaries[kind] = {"mean_gap_interval_width_when_defined": mean(widths) if widths else None,
            "draws_with_interval": len(widths), "mean_reviewer1_misses_observed": mean(misses),
            "draws_conclusive": sum(status != "inconclusive" for status in conclusive),
            "draws_confirmed": sum(status != "inconclusive" and status ==
                                   census["independence_on_advances"]["status"] for status in conclusive),
            "reviewer2_calls_per_draw": sum(budgets.values()),
            "reviewer1_calls_per_draw": (sum(budgets.values()) if kind == "paired_srs" else
                                         sum(population.values()))}
    return {"scope": "Finite replay on the scored records of the reserved review", "population": population,
            "budget": budgets, "replicates": count, "seed": protocol["iteration_budget"]["seed"],
            "census_independence": census["independence_on_advances"], "designs": summaries,
            "input_sha256": hashes}


def replay_wilson(original_path, protocol):
    original = read_json(original_path)
    rows = original["records"]
    reference = {row["id"]: row["label"] for row in rows}
    qwen = {row["id"]: "D" if row["policies"]["r1"] else "K" for row in rows}
    luna = {row["id"]: "D" if row["policies"]["r2"] else "K" for row in rows}
    configuration = dict(protocol, scope={"review": "wilson", "role": "historical_replay",
        "reference": "Archived first-stage advancement; evaluated six remaining expert Advances and a probability sample of Drops."},
        pair={"reviewer1": "historical Qwen3.5-9B operating point", "reviewer2": "historical GPT-6 Luna low"})
    design = {"kind": "paired_srs", "population": original["frame"], "selected_ids": list(reference)}
    certificate = certify(reference, qwen, luna, design, configuration)
    old_names = {"DD": "both_drop", "DK": "r1_only_drop", "KD": "r2_only_drop", "KK": "both_keep"}
    for label, cells in certificate["paired_counts"].items():
        for cell, outcome in cells.items():
            if outcome["observed"] != original["paired_cells"][label][old_names[cell]]:
                raise ValueError("The revised certifier did not reproduce the legacy paired counts")
    certificate["legacy_certificate_sha256"] = digest(original_path)
    certificate["legacy_conditional_minus_marginal"] = original["conditional_minus_marginal"]
    return certificate


def display_status(status):
    return status.replace("_", " ")


def show_case():
    example = read_json(DATA / "example.json")
    votes = read_votes(DATA / "reviews" / example["review"] / "votes.jsonl")
    row = votes[example["id"]]
    labels = {"Keep": "Advance", "K": "Advance", "Drop": "Drop", "D": "Drop"}
    print(example["title"])
    print(f'Expert: {labels[row["label"]]} | Qwen: {labels[row["qwen"]]} | Luna: {labels[row["luna"]]}')
    print(example["luna_reason_summary"])


def run_source(reviews, protocol, protocol_hash, output):
    topic = protocol["source_review"]
    certificate = issue(reviews / topic, protocol)
    certificate["protocol_sha256"] = protocol_hash
    write_json(output / "source-certificate.json", certificate)
    gap = certificate["independence_on_advances"]
    shared = certificate["paired_counts"]["Keep"]["DD"]["observed"]
    pair_rates = certificate["metrics"]["both_drop"]
    advances = pair_rates["false_exclusion"]["population"]
    low, high = pair_rates["false_advance"]["interval"]
    print(f"{REVIEW_NAMES[topic]} source certificate")
    print(f"  Both models missed {shared} of {advances} expert Advances ({shared / advances:.1%}).")
    print(f'  Luna missed {gap["after_reviewer1_error"]["estimate"]:.1%} when Qwen missed, '
          f'and {gap["after_reviewer1_correct"]["estimate"]:.1%} when Qwen advanced.')
    print(f'  Gap: {100 * gap["estimate"]:+.1f} percentage points → {display_status(gap["status"])}.')
    print(f'  Pair false advance: {pair_rates["false_advance"]["estimate"]:.1%} '
          f'(95% archive interval {low:.1%} to {high:.1%}).')
    return certificate


def run_targets(reviews, protocol, protocol_hash, output):
    source_path = output / "source-certificate.json"
    if not source_path.is_file():
        raise FileNotFoundError("Issue the source first in this output folder.")
    source = read_json(source_path)
    if source["protocol_sha256"] != protocol_hash:
        raise ValueError("The protocol changed since the source certificate was issued")
    targets = {}
    for topic in protocol["target_reviews"]:
        targets[topic] = issue(reviews / topic, protocol)
        write_json(output / f"{topic}-certificate.json", targets[topic])
    transfer = compare(source, list(targets.values()))
    transfer["source_certificate_sha256"] = digest(source_path)
    write_json(output / "transfer.json", transfer)
    print("Held-out comparisons")
    for episode in transfer["episodes"]:
        topic = episode["target"]
        outcome = display_status(episode["findings"]["independence"]["outcome"])
        target = targets[topic]
        missed = target["paired_counts"]["Keep"]["DD"]["observed"]
        rate = target["metrics"]["both_drop"]["false_exclusion"]
        print(f'  {REVIEW_NAMES[topic]}: {outcome}. The pair missed {missed}/{rate["population"]} '
              f'({rate["estimate"]:.1%}, {rate["status"]} at {rate["limit"]:.0%}).')
    return targets


def run_additional(reviews, protocol, output, certificates):
    topic = protocol["iteration_target"]
    certificates[topic] = issue(reviews / topic, protocol)
    write_json(output / f"{topic}-certificate.json", certificates[topic])
    ssri_audit = iteration(reviews / topic, protocol)
    write_json(output / "iteration.json", ssri_audit)

    ivermectin_audit = iteration(reviews / "ivm", protocol)
    ivermectin_audit["scope"] = "Exploratory fixed-frame replay on ivermectin, which was already a primary target."
    write_json(output / "ivm-iteration-sensitivity.json", ivermectin_audit)
    uniform = ivermectin_audit["designs"]["paired_srs"]
    targeted = ivermectin_audit["designs"]["reviewer1_stratified"]
    print("Targeted audit replay")
    print(f'  Ivermectin interval width: {100 * uniform["mean_gap_interval_width_when_defined"]:.1f} '
          f'→ {100 * targeted["mean_gap_interval_width_when_defined"]:.1f} percentage points.')
    print(f'  SSRIs: {display_status(ssri_audit["census_independence"]["status"])}.')

    write_json(output / "wilson-replay-certificate.json", replay_wilson(DATA / "wilson.json", protocol))
    write_json(output / "policy-comparisons.json", compare_policies(DATA, certificates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "case", "source", "targets"))
    parser.add_argument("--output", type=Path, help="Write replay JSON to this directory")
    args = parser.parse_args()
    if args.stage == "case":
        show_case()
        return
    if args.stage == "targets" and args.output is None:
        parser.error("Provide the output directory that contains the source certificate.")
    output = args.output or Path(mkdtemp(prefix="cs598-t10-"))
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = DATA / "protocol.json"
    protocol = read_json(protocol_path)
    protocol_hash = digest(protocol_path)
    reviews = DATA / "reviews"
    if args.stage in {"all", "source"}:
        source = run_source(reviews, protocol, protocol_hash, output)
    if args.stage in {"all", "targets"}:
        targets = run_targets(reviews, protocol, protocol_hash, output)
    if args.stage == "all":
        certificates = {protocol["source_review"]: source, **targets}
        run_additional(reviews, protocol, output, certificates)
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
