"""Independently check receipt identity, accounting, phase order, and library replays."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from math import comb, isclose
from pathlib import Path

from confirmatory import HERE, PROTOCOL, digest, get_batches, hosted, read, source_design, target_design
from analyze_confirmatory import analyze, issue


def record_plan(frames, names, slot):
    return {packet: (name, id_, fp)
            for packet, name, id_, _, fp in get_batches(frames, names, slot)}


def verify_statistics(results):
    """Recompute the primary tail with exact rational arithmetic."""
    primary = results["primary_family_test"]
    n = primary["observed_sample"]
    population = primary["eligible_population"]
    threshold = Fraction(str(PROTOCOL["alpha"]))
    minimum = Fraction(1, 20)
    wins = 0
    for row in results["family_results"]:
        chances = row["expected_correct_dependence"]
        delta = chances["balanced"] - chances["uniform"]
        win = delta >= float(minimum) - 1e-12
        if win != row["win"] or not isclose(delta, row["effect"], abs_tol=1e-12):
            raise ValueError("An audit gain does not match its paired expected decisions")
        wins += win
        for arm in ("balanced", "uniform"):
            outcome = row["expected_audit_safety"][arm]
            coverage = outcome["joint_cover"]
            if coverage < 1 - float(threshold) - 1e-12 or coverage > 1 + 1e-12:
                raise ValueError("Joint interval coverage differs from its finite-frame guarantee")
            mass = sum(value for event, value in outcome.items() if event != "joint_cover")
            if not isclose(mass, 1, rel_tol=0, abs_tol=1e-10):
                raise ValueError("Gate decision probabilities do not sum to one")
    if wins != primary["observed_wins"] or len(results["family_results"]) != n:
        raise ValueError("Primary test does not count one outcome per sampled review family")

    denominator = comb(population, n)

    def tail(successes):
        return Fraction(sum(comb(successes, x) * comb(population - successes, n - x)
                            for x in range(max(wins, n - population + successes), min(n, successes) + 1)),
                        denominator)

    p = tail(population // 2)
    lower = next(s for s in range(population + 1) if tail(s) >= threshold)
    if (primary["reject_null"] != (p < threshold) or
            not isclose(float(p), primary["p_one_sided"], rel_tol=1e-12, abs_tol=0) or
            not isclose(lower / population, primary["lower_95"], abs_tol=1e-12)):
        raise ValueError("Primary test or confidence bound failed independent inversion")
    print("Independent exact family tail", p, "and lower limit", Fraction(lower, population))


def verify(directory, frames_path):
    frames = read(frames_path)
    file_lock = read(directory / "plan.json")
    if (file_lock["frames_sha256"] != digest(frames_path) or file_lock["protocol"] != PROTOCOL or
            file_lock["runner_sha256"] != digest(HERE / "confirmatory.py")):
        raise ValueError("Frame or protocol differs from the locked manifests")
    if (set(frames["source"]) & set(frames["target_bank"]) or
            set(frames["source"] + frames["target_bank"]) != set(frames["frames"])):
        raise ValueError("Confirmatory source and target frames must be distinct and exhaust the bank")
    if source_design(frames) != read(directory / "source-samples.json"):
        raise ValueError("Failed to reproduce the matched source samples")
    stage1 = read(directory / "reviewer1.json")
    selection = read(directory / "selection.json")
    if target_design(frames, stage1) != selection:
        raise ValueError("Failed to reproduce eligibility and the random target draw")
    one, two = PROTOCOL["reviewer1"], PROTOCOL["reviewer2"]
    ordered_roles = [(one, sorted(frames["frames"])), (two, frames["source"]),
                     (two, selection["target_families"])]
    expected = {}
    stages = {}
    for i, (slot, group) in enumerate(ordered_roles):
        packets = record_plan(frames, group, slot)
        expected |= packets
        stages |= dict.fromkeys(packets, i)
    if len(expected) != sum(len(frames["frames"][name]["inputs"])
                            for _, names in ordered_roles for name in names):
        raise ValueError("Duplicated or conflicting score requests")
    if sum(len({r["id"] for r in e["inputs"]}) for e in frames["frames"].values()) != len({
            r["id"] for e in frames["frames"].values() for r in e["inputs"]}):
        raise ValueError("IDs recur across review families")

    ledger = hosted.Ledger(directory / "packets.jsonl")
    by_attempt = {}
    completed = set()
    got = defaultdict(lambda: defaultdict(dict))
    provider_times = defaultdict(list)
    gen_ids = set()
    observed_orders = []
    costs = Counter()
    reasons = Counter()
    legacy_fallbacks = {}
    for event in ledger.rows:
        attempt = event["attempt"]
        if event["event"] == "reserve":
            if attempt in by_attempt:
                raise ValueError("Attempt IDs must be unique")
            packet = event["packet"]
            if (event["family"], event["id"], event["body_sha256"]) != expected[packet]:
                raise ValueError(f"Request body differs from the frozen input for {event['family']}")
            by_attempt[attempt] = event
            observed_orders.append(stages[packet])
        elif event["event"] == "response":
            reserve = by_attempt.pop(attempt)
            packet = reserve["packet"]
            id_ = reserve["id"]
            vote = hosted.validated_response(event["response"], reserve["slot"], [id_])
            if vote is None and event.get("advance_on_unusable_output"):
                vote = {id_: "K"}
                reasons["advance_on_unusable_output"] += 1
            if vote != event["votes"]:
                raise ValueError("Saved vote differs from the validated provider response")
            returned_id = event["response"]["id"]
            if returned_id in gen_ids:
                raise ValueError("One billed generation was used twice")
            gen_ids.add(returned_id)
            provider_times[stages[packet]].append(event["response"]["created"])
            cost = Decimal(event["cost"])
            received = Decimal(str(event["response"]["usage"]["cost"]))
            if not 0 <= cost <= Decimal(reserve["maximum"]) or cost != received:
                raise ValueError("A billed receipt differs from its recorded cost or reservation")
            costs[reserve["slot"]] += cost
            if vote:
                if packet in completed:
                    raise ValueError("Unexpected extra valid response to one scoring packet")
                completed.add(packet)
                name = reserve["family"]
                got[stages[packet]][name][id_] = vote[id_]
            else:
                legacy_fallbacks[packet] = (reserve["family"], id_)
        elif event["event"] in ("reconciled", "uncharged"):
            by_attempt.pop(attempt)
            if Decimal(event["cost"]) != 0:
                raise ValueError("Unsettled provider charge in an uncharged event")
            reasons[event["event"]] += 1
        elif event["event"] == "charged_unreturned":
            reserve = by_attempt.pop(attempt)
            cost = Decimal(event["cost"])
            if (not 0 < cost <= Decimal(reserve["maximum"]) or cost !=
                    Decimal(event["key_usage_after"]) - Decimal(event["key_usage_before"])):
                raise ValueError("A lost receipt does not reconcile with the dedicated key")
            costs[reserve["slot"]] += cost
            reasons[event["event"]] += 1
        else:
            raise ValueError("Unrecognized ledger event")
    for packet, (family, id_) in legacy_fallbacks.items():
        if packet not in completed:
            completed.add(packet)
            got[stages[packet]][family][id_] = "K"
            reasons["legacy_advance_on_unusable_output"] += 1
    if by_attempt or completed != expected.keys():
        raise ValueError("Incomplete or unresolved scoring ledger")
    if observed_orders != sorted(observed_orders):
        raise ValueError("A later study phase scored before the previous one was complete")
    times = read(directory / "issuance-timing.json")
    if (times["issued_sha256"] != digest(directory / "issued.json") or
            max(provider_times[1]) != times["source_last_provider_created_unix"] or
            min(provider_times[2]) != times["first_target_provider_created_unix"] or
            not max(provider_times[1]) * 10**9 < times["local_certificate_write_unix_ns"] <
            min(provider_times[2]) * 10**9):
        raise ValueError("Source issuance did not precede all returned target generations")
    for phase, name in enumerate(("reviewer1", "source-reviewer2", "target-reviewer2")):
        if got[phase] != read(directory / f"{name}.json"):
            raise ValueError("Stored prediction frame differs from the raw validated receipts")

    before = digest(directory / "results.json")
    issue(directory, frames_path)
    analyze(directory, frames_path)
    if digest(directory / "results.json") != before:
        raise ValueError("Analysis replay changed the frozen result")
    result = read(directory / "results.json")
    if Decimal(result["usage"]["study_cost_usd"]) != sum(costs.values(), Decimal(0)):
        raise ValueError("Study accounting does not match independently added receipts")
    verify_statistics(result)
    print("Verified", len(completed), "frozen screening packets,"
          "one observation per held-out family, and exact replay.")
    print("Settled costs by route", {k: str(v) for k, v in costs.items()})
    print("Transport exceptions", dict(reasons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    verify(args.run, args.frames)
