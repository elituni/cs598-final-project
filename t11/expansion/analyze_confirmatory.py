"""Issue source certificates before target scoring and replay the frozen family-level test."""

import argparse
from collections import Counter
from decimal import Decimal
from functools import lru_cache
import json
from math import floor
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from confirmatory import PROTOCOL, freeze_or_verify, hosted, policy, target_design
from finite_expectation import audit_outcomes, compare, compare_correct_decisions, hypergeom_support
from study import (certificate_action, config, decision_outcome, decision_summary, digest, interval_contains,
                   read, srs, weighted_certificate)
import certify

CLINICAL_INTERVENTIONS = {
    "synergy/Butink_2023", "synergy/Toffalini_2021", "synergy/van_Ballegooijen_2024",
    "synergy/van_Dis_2019", "vembye/NIPH/First episode psychosis", "vembye/NIPH/Rotator cuff tears",
    "vembye/friends",
}


def frame_votes(manifest, name, first, second, fraction, ids=None):
    reference = {record["id"]: record["label"] for record in manifest["frames"][name]["inputs"]}
    selected = list(reference) if ids is None else ids
    first_votes = {r: policy(first[name][r], r, fraction) for r in selected}
    second_votes = {r: second[name][r] for r in selected}
    design = {"kind": "paired_srs", "selected_ids": selected,
              "population": {label: sum(y == label for y in reference.values())
                             for label in ("Keep", "Drop")}}
    return reference, first_votes, second_votes, design


def issue(directory, manifest_path):
    manifest = read(manifest_path)
    first = read(directory / "reviewer1.json")
    second = read(directory / "source-reviewer2.json")
    selected = read(directory / "source-samples.json")
    fraction = PROTOCOL["transfer_fixed_drop_fraction"]
    settings = config("B", "D", "fixed operating point")
    anchor, = selected["single"]
    single = srs(*frame_votes(manifest, anchor, first, second, fraction, selected["single"][anchor]), settings)
    multiple = weighted_certificate({
        name: frame_votes(manifest, name, first, second, fraction, ids) for name, ids in selected["four"].items()
    }, settings)
    per_source_actions = {name: certificate_action(certificate)
                          for name, certificate in multiple["per_review"].items()}
    majority = next((action for action in ("admit", "reject")
                     if sum(vote == action for vote in per_source_actions.values()) * 2 > len(per_source_actions)),
                    "abstain")
    issued = {"frames_sha256": digest(manifest_path),
              "selection_sha256": digest(directory / "selection.json"),
              "source_samples_sha256": digest(directory / "source-samples.json"),
              "source_votes_sha256": digest(directory / "source-reviewer2.json"),
              "source_majority": {"all_source_actions": per_source_actions, "action": majority},
              "certificates": {"single": single, "four": multiple}}
    freeze_or_verify(directory / "issued.json", json.loads(json.dumps(issued, default=float)))
    print("Source certificates issued before any held-out Reviewer 2 calls.")


def upper_tail(population, positive, n, observed):
    return sum(weight for k, weight in hypergeom_support(population, positive, n) if k >= observed)


def family_test(population, n, observed, alpha):
    null_count = floor(population / 2)
    p = upper_tail(population, null_count, n, observed)
    nonrejected = [positives for positives in range(population + 1)
                   if upper_tail(population, positives, n, observed) >= alpha]
    return {"eligible_population": population, "observed_sample": n, "observed_wins": observed,
            "sample_share": observed / n, "null_count": null_count, "p_one_sided": p,
            "lower_95": min(nonrejected) / population,
            "reject_null": p < alpha,
            "power_at_75pct": sum(weight for k, weight in hypergeom_support(
                population, -(-3 * population // 4), n) if upper_tail(population, null_count, n, k) < alpha)}


def family_result(manifest, name, first, second, fraction):
    all_refs, first_votes, second_votes, design = frame_votes(manifest, name, first, second, fraction)
    refs = {r: y for r, y in all_refs.items() if y == "Keep"}
    pred1 = {r: first_votes[r] for r in refs}
    pred2 = {r: second_votes[r] for r in refs}
    joints = Counter(pred1[r]+pred2[r] for r in refs)
    sizes = (joints["DD"] + joints["DK"], joints["KD"] + joints["KK"])
    positives = (joints["DD"], joints["KD"])
    budget = min(60, len(refs) // 2)
    expected = compare_correct_decisions(sizes, positives, budget)
    widths = compare(sizes, positives, budget)
    effect = expected["balanced"] - expected["uniform"]
    truth = srs(all_refs, first_votes, second_votes, design, config("B", "D", "held-out family frame"))
    row = {"family": name, "domain": manifest["frames"][name]["domain"], "fraction_of_drops_retained": fraction,
           "advances": len(refs), "step2_audit_budget": budget, "r1_misses": sizes[0],
           "gap": truth["independence_on_advances"]["estimate"],
           "shared_miss": truth["metrics"]["both_drop"]["false_exclusion"]["estimate"],
           "both_false_advance": truth["metrics"]["both_drop"]["false_advance"]["estimate"],
           "truth": certificate_action(truth), "expected_correct_dependence": expected,
           "expected_widths": widths, "effect": effect, "win": effect >= .05 - 1e-12,
           "expected_audit_safety": audit_outcomes(sizes, positives, budget)}
    return row


def analyze(directory, manifest_path):
    manifest = read(manifest_path)
    approved = read(directory / "plan.json")
    if approved["frames_sha256"] != digest(manifest_path):
        raise ValueError("Frame digest changed")
    source = read(directory / "issued.json")
    selection = read(directory / "selection.json")
    if (source["selection_sha256"] != digest(directory / "selection.json") or
            source["frames_sha256"] != digest(manifest_path)):
        raise ValueError("Source certificate must predate the exact frozen holdout")
    first, second = (read(directory / f"{stage}.json") for stage in ("reviewer1", "target-reviewer2"))
    if selection != target_design(manifest, first):
        raise ValueError("Current first-reviewer votes would change the locked selection")
    selected = selection["target_families"]
    known = set(selected)
    if set(second) != known:
        raise ValueError("Target vote archive differs from the locked family draw")
    for name in selected:
        good = {row["id"] for row in manifest["frames"][name]["inputs"]}
        if good != set(second[name]):
            raise ValueError(f"Incomplete original target frame: {name}")
    cache = lru_cache(maxsize=50000)(certify.cell_count)
    with patch.object(certify, "cell_count", cache):
        family_results = [family_result(manifest, name, first, second, selection["policies"][name])
                          for name in selected]
    separate_transfer = []
    majority_transfer = []
    majority = source["source_majority"]["action"]
    for name in selected:
        p = PROTOCOL["transfer_fixed_drop_fraction"]
        target = srs(*frame_votes(manifest, name, first, second, p), config("B", "D", "fixed operating point"))
        decision = certificate_action(target)
        majority_transfer.append({"family": name, "source_action": majority, "target_action": decision,
                                  "decision_outcome": decision_outcome(majority, decision)})
        for arm, cert in source["certificates"].items():
            source_action = certificate_action(cert)
            separate_transfer.append({"family": name, "arm": arm, "source_action": source_action,
                                      "target_action": decision, "decision_outcome": decision_outcome(source_action, decision),
                                      "gap_covered": interval_contains(cert["independence_on_advances"],
                                                                         target["independence_on_advances"]),
                                      "shared_miss_covered": interval_contains(
                                          cert["metrics"]["both_drop"]["false_exclusion"],
                                          target["metrics"]["both_drop"]["false_exclusion"])})
    primary = family_test(selection["eligible_count"], len(selected),
                          sum(row["win"] for row in family_results), PROTOCOL["alpha"])
    strict = [r for r in family_results if r["family"] in CLINICAL_INTERVENTIONS]
    health = [r for r in family_results if r["domain"] == "health"]
    costs = [hosted.usage_summary(hosted.Ledger(path / "packets.jsonl")) for path in
             (HERE.parent / "hosted-output", HERE / "recall-development", directory)]
    lost = [row for row in hosted.Ledger(directory / "packets.jsonl").rows
            if row["event"] == "charged_unreturned"]
    lost_cost = sum((Decimal(row["cost"]) for row in lost), Decimal(0))
    results = {"protocol": PROTOCOL, "primary_family_test": primary, "family_results": family_results,
               "subgroups": {"health_specialty": {"families": len(health), "wins": sum(r["win"] for r in health)},
                              "clinical_interventions": {"families": len(strict), "wins": sum(r["win"] for r in strict)}},
               "usage": {"returned_receipts": costs[-1], "charged_without_receipt": len(lost),
                         "charged_without_receipt_usd": str(lost_cost),
                         "study_cost_usd": str(Decimal(costs[-1]["cost_usd"]) + lost_cost),
                         "all_project_cost_usd": str(sum(
                             (Decimal(item["cost_usd"]) for item in costs), lost_cost))},
               "prospective_transfer": separate_transfer,
               "source_majority_matched_budget": {"comparisons": majority_transfer,
                                                  "summary": decision_summary(majority_transfer)},
               "transfer_summary": {arm: decision_summary([r for r in separate_transfer if r["arm"] == arm])
                                    for arm in source["certificates"]}}
    freeze_or_verify(directory / "results.json", json.loads(json.dumps(results, default=float)))
    print(primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("issue", "analyze"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    parsed = parser.parse_args()
    if parsed.phase == "issue":
        issue(parsed.directory, parsed.manifest)
    else:
        analyze(parsed.directory, parsed.manifest)
