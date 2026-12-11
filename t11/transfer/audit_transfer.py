"""Replay matched uniform and balanced source audits before target scoring."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
import time

from evaluate import bounds, dependence_outcome, normalized, stored_votes
from pilot import digest, freeze_or_verify, hosted, read
from pilot_allocation import allocations
from study import certificate_action, certify, config, decision_outcome

SPEC = Path(__file__).with_name("stratified-transfer-protocol.json")


def certificate(reference, first, second, ids, settings):
    design = {"kind": "reviewer1_stratified", "population": dict(Counter(reference.values())),
              "selected_ids": ids}
    return certify(reference, first, {i: second[i] for i in ids}, design, settings)


def issue(out, design, plan):
    rules = read(SPEC)
    source = stored_votes(out, "source", plan)
    anchor, = design["source_samples"]["single"]
    reference = {r["id"]: r["label"] for r in design["frames"][anchor]["inputs"]}
    advances, drops = (sorted(i for i, label in reference.items() if label == value)
                       for value in ("Keep", "Drop"))
    evidence = {}
    for a, b in plan["pairs"]:
        first, second = source[a][anchor], source[b][anchor]
        groups = [[i for i in advances if first[i] == value] for value in ("D", "K")]
        settings = config(a, b, "Matched historical audit on the scored anchor subframe")
        for budget in rules["advances_per_audit"]:
            for arm in rules["arms"]:
                rng = Random(f"{rules['seed']}:{a}{b}:{budget}:{arm}")
                selected = (rng.sample(advances, budget) if arm == "uniform" else
                            [i for group, quota in zip(groups, allocations(tuple(map(len, groups)), budget))
                             for i in rng.sample(group, quota)])
                ids = sorted(selected + drops)
                evidence[f"{a}{b}/{budget}/{arm}"] = {"pair": a+b, "budget": budget, "arm": arm,
                    "source_ids": ids, "certificate": certificate(reference, first, second, ids, settings)}
    path = out / "stratified-issued.json"
    if not path.exists():
        heldout = set(design["target_bank"])
        if any(row.get("family") in heldout for row in hosted.Ledger(out / "packets.jsonl").rows):
            raise ValueError("The matched source audits must issue before any target requests")
    freeze_or_verify(path, normalized({"protocol_sha256": digest(SPEC), "certificates": evidence,
                     "base_source_issuance_sha256": digest(out / "issued.json")}))
    timing = out / "stratified-issuance-timing.json"
    if not timing.exists():
        freeze_or_verify(timing, {"issued_sha256": digest(path), "local_issued_unix_ns": time.time_ns()})
    counts = Counter(certificate_action(row["certificate"]) for row in evidence.values())
    print("Issued matched historical audit certificates:", dict(counts))


def analyze(out, design):
    path = out / "stratified-issued.json"
    timing = read(out / "stratified-issuance-timing.json")
    frozen = read(path)
    if (timing["issued_sha256"] != digest(path) or frozen["protocol_sha256"] != digest(SPEC)
            or frozen["base_source_issuance_sha256"] != digest(out / "issued.json")):
        raise ValueError("The matched audit certificates changed after issuance")
    heldout = set(design["target_bank"])
    reservation_times = [x["local_event_unix_ns"] for x in hosted.Ledger(out / "packets.jsonl").rows
                         if x["event"] == "reserve" and x["family"] in heldout]
    if timing["local_issued_unix_ns"] >= min(reservation_times):
        raise ValueError("Matched source audit certificate issuance followed a target request")
    outcomes = read(out / "results.json")["comparisons"]
    targets = {(r["pair"], r["family"]): r for r in outcomes if r["arm"] == "single"}
    results = {}
    for key, issued in frozen["certificates"].items():
        cert = issued["certificate"]
        first_action = certificate_action(cert)
        dep = cert["independence_on_advances"]["status"]
        rows = []
        for family in design["target_sample"] + design["target_reserve"]:
            target = targets[issued["pair"], family]
            rows.append({"family": family,
                         "gate_transfer": decision_outcome(first_action, target["target_action"]),
                         "dependence_transfer": dependence_outcome(dep, target["target_dependence"])})
        sample = rows[:len(design["target_sample"])]
        endpoints = {"decisive_correct": sum(r["gate_transfer"] in ("correct_admit", "correct_reject")
                                             for r in sample)}
        if first_action == "admit":
            endpoints["admit_unconfirmed"] = sum(r["gate_transfer"] != "correct_admit" for r in sample)
        if dep != "inconclusive":
            endpoints["dependence_confirmed"] = sum(r["dependence_transfer"] == "confirmed" for r in sample)
        results[key] = {"source_action": first_action, "source_dependence": dep, "rows": rows,
                        "sample_bounds": {k: bounds(n, len(sample), len(rows)) for k, n in endpoints.items()}}
    freeze_or_verify(out / "stratified-results.json", results)
    print("Matched source-audit transfer evaluated for", len(results), "issued certificates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("issue", "analyze"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    design, plan = (read(args.run / name) for name in ("frames.json", "protocol.json"))
    if args.phase == "issue":
        issue(args.run, design, plan)
    else:
        analyze(args.run, design)
