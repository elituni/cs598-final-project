"""Issue source evidence, evaluate whole-review transfer, and replay an improved audit."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from certify import certify, LABELS, read_rows
from prepare_reviews import write_json


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def predictions(folder):
    reference = read_rows(folder / "reference.json", "label", LABELS)
    qwen_path = folder / "qwen.jsonl"
    qwen = read_rows(qwen_path, "verdict", "KD")
    luna = {}
    packets = sorted(folder.glob("luna-[0-9][0-9].jsonl"))
    for packet in packets:
        for key, verdict in read_rows(packet, "verdict", "KD").items():
            if key in luna:
                raise ValueError(f"Duplicate Luna ID {key}")
            luna[key] = verdict

    instruction = (folder / "instruction.txt").read_text()
    qwen_manifest = load(folder / "qwen.manifest.json")
    luna_manifest = load(folder / "luna.manifest.json")
    input_path = folder / "inputs.json"
    if (qwen_manifest["instruction"] != instruction.strip() or
            luna_manifest["instructions"] != instruction or
            load(folder / "scope.json")["criteria_sha256"] != digest(folder / "instruction.txt") or
            qwen_manifest["inputs_sha256"] != sha256(json.dumps(load(input_path), sort_keys=True).encode()).hexdigest() or
            luna_manifest["input_sha256"] != digest(input_path) or
            qwen_manifest["model"] != "Qwen3.5-4B" or
            qwen_manifest["weight_sha256"] != "13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983" or
            qwen_manifest["backend"] != "cpu" or
            luna_manifest["model"] != "gpt-6-luna" or
            luna_manifest["reasoning_effort"] != "low" or luna_manifest["batch_size"] != 8 or
            luna_manifest["service_tier"] != "standard"):
        raise ValueError(f"Prediction settings differ from the frozen pair for {folder.name}")
    artifact_paths = [folder / name for name in ("reference.json", "scope.json", "design.json",
        "inputs.json", "instruction.txt", "qwen.manifest.json", "luna.manifest.json", "qwen.jsonl")]
    hashes = {path.name: digest(path) for path in artifact_paths + packets}
    qwen_rows = [json.loads(line) for line in qwen_path.read_text().splitlines()]
    events = [json.loads(line) for path in sorted(folder.glob("luna-*.events.jsonl"))
              for line in path.read_text().splitlines() if line]
    usage = [event["usage"] for event in events if event["type"] == "turn.completed"]
    effort = {"new_expert_screening_labels": 0,
              "reference_labels_joined": len(reference), "qwen_record_calls": len(qwen),
              "luna_successful_packets": len(packets), "luna_record_decisions": len(luna),
              "qwen_prompt_tokens": sum(row["prompt_tokens"] for row in qwen_rows),
              "qwen_output_tokens": sum(row["output_tokens"] for row in qwen_rows),
              "qwen_elapsed_seconds_sum": sum(row["seconds"] for row in qwen_rows),
              "luna_input_tokens_all_recorded_attempts": sum(row["input_tokens"] for row in usage),
              "luna_output_tokens_all_recorded_attempts": sum(row["output_tokens"] for row in usage),
              "paid_api_usd": 0, "staff_minutes": None}
    return reference, qwen, luna, hashes, effort


def issue(folder, protocol):
    reference, first, second, hashes, effort = predictions(folder)
    configuration = dict(protocol, scope=load(folder / "scope.json"))
    certificate = certify(reference, first, second, load(folder / "design.json"), configuration)
    certificate.update(artifact_sha256=hashes, effort=effort)
    return certificate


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
    configuration = dict(protocol, scope=load(folder / "scope.json"))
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
    original = load(original_path)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("issue", "evaluate", "iterate", "replay-wilson", "sensitivity"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--results", type=Path, help="Write results outside the saved run directory")
    parser.add_argument("--wilson-certificate", type=Path,
                        default=Path(__file__).resolve().parent.parent / "refinement/final/certificate.json")
    args = parser.parse_args()
    run = args.run
    results = args.results or run
    results.mkdir(parents=True, exist_ok=True)
    protocol = load(run / "protocol.json")
    source_path = results / "source-certificate.json"
    if args.step == "replay-wilson":
        certificate = replay_wilson(args.wilson_certificate, protocol)
        write_json(results / "wilson-replay-certificate.json", certificate)
        print(json.dumps(certificate["independence_on_advances"], indent=2))
    elif args.step == "issue":
        certificate = issue(run / protocol["source_review"], protocol)
        certificate["protocol_sha256"] = digest(run / "protocol.json")
        write_json(source_path, certificate)
        print(json.dumps(findings(certificate), indent=2))
    elif args.step == "evaluate":
        source = load(source_path)
        if source["protocol_sha256"] != digest(run / "protocol.json"):
            raise ValueError("The protocol changed since source certification")
        targets = [issue(run / topic, protocol) for topic in protocol["target_reviews"]]
        for target in targets:
            write_json(results / f"{target['scope']['review']}-certificate.json", target)
        result = compare(source, targets)
        result["source_certificate_sha256"] = digest(source_path)
        write_json(results / "transfer.json", result)
        print(json.dumps(result["hypothetical_workflow_comparison"], indent=2))
    elif args.step == "iterate":
        if not (results / "transfer.json").is_file():
            raise ValueError("Evaluate the primary targets before opening the iteration target labels")
        certificate = issue(run / protocol["iteration_target"], protocol)
        write_json(results / f"{protocol['iteration_target']}-certificate.json", certificate)
        result = iteration(run / protocol["iteration_target"], protocol)
        write_json(results / "iteration.json", result)
        print(json.dumps(result["designs"], indent=2))
    else:
        if not (results / "iteration.json").is_file():
            raise ValueError("Run the reserved iteration target before the exploratory sensitivity check")
        result = iteration(run / "ivm", protocol)
        result["scope"] = "Exploratory fixed-frame replay on ivermectin, which was already a primary target."
        write_json(results / "ivm-iteration-sensitivity.json", result)
        print(json.dumps(result["designs"], indent=2))


if __name__ == "__main__":
    main()
