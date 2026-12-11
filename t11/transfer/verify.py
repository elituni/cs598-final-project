"""Reconstruct the frozen transfer experiment from raw screening receipts."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from math import comb, isclose
from pathlib import Path
from random import Random
from unittest.mock import patch

from archive_bank import normalize_title
from evaluate import PROMPTS, ROUTES, analyze, issue
from pilot import OLD_RUN, PILOT, STRICT_PILOT, TRANSFER, StudyLedger, digest, freeze_or_verify, hosted, read
from study import config


def check_design(design):
    source, target = set(design["source"]), set(design["target_bank"])
    sample, reserve = design["target_sample"], design["target_reserve"]
    old = read(OLD_RUN / "frames.json")
    old_pairs = set(old["source"]) | set(read(OLD_RUN / "selection.json")["target_families"])
    if (source & target or target & old_pairs or source | target != design["frames"].keys()
            or len(target) != 36 or len(sample) != 30 or set(sample) & set(reserve)
            or set(sample + reserve) != target
            or Random(design["target_seed"]).sample(sorted(target), len(sample)) != sample):
        raise ValueError("Source/target independence or the 30-family random draw failed replay")
    all_ids = set()
    all_titles = set()
    for name, frame in design["frames"].items():
        records = frame["inputs"]
        ids = {row["id"] for row in records}
        titles = {normalize_title(row["title"]) for row in records}
        if len(ids) != len(records) or len(titles) != len(records) or ids & all_ids or titles & all_titles:
            raise ValueError(f"Duplicated records or titles in {name}")
        all_ids.update(ids)
        all_titles.update(titles)
        counts = Counter(row["label"] for row in records)
        population = frame["population_counts"]
        if name in target and (counts["Keep"] != population["Keep"]
                               or counts["Drop"] != min(60, population["Drop"])):
            raise ValueError(f"Invalid held-out Advance census or Drop workload sample in {name}")
    for arm, families in design["source_samples"].items():
        expected = {"Keep": 600 // len(families), "Drop": 120 // len(families)}
        for name, ids in families.items():
            labels = {r["id"]: r["label"] for r in design["frames"][name]["inputs"]}
            if name not in source or len(ids) != len(set(ids)) or Counter(labels[i] for i in ids) != expected:
                raise ValueError(f"Mismatched source allocation in {arm}/{name}")


def expected_requests(design, plan):
    requests = {}
    for phase, names in (("source", design["source"]), ("target", design["target_bank"])):
        for slot in plan["models"]:
            with patch.dict(hosted.PANEL, {"system_prompt": PROMPTS[slot]}):
                for name in names:
                    frame = design["frames"][name]
                    criteria = f"Review: {frame['title']}\nEligibility criteria: {frame['criteria']}"
                    for row in frame["inputs"]:
                        payload = hosted.body_for(ROUTES[slot], criteria, [row])
                        fingerprint = sha256(payload).hexdigest()
                        packet = sha256(hosted.canonical([slot, name, fingerprint])).hexdigest()
                        if packet in requests:
                            raise ValueError("Duplicate scoring packet")
                        requests[packet] = (phase, slot, name, row["id"], fingerprint)
    return requests


def check_receipts(directory, design, plan, source_only):
    timing = None if source_only else read(directory / "issuance-timing.json")
    if timing is not None and timing["issued_sha256"] != digest(directory / "issued.json"):
        raise ValueError("The issuance seal does not match the saved source certificates")
    ledger = StudyLedger(directory / "packets.jsonl", Decimal(0))
    expected = expected_requests(design, plan)
    if source_only:
        expected = {packet: row for packet, row in expected.items() if row[0] == "source"}
    pending, completed, gen_ids = {}, set(), set()
    votes = defaultdict(lambda: defaultdict(dict))
    costs, tokens, exceptions = Counter(), defaultdict(Counter), Counter()
    provider_times = defaultdict(list)
    retry_events = defaultdict(list)
    for error in hosted.Ledger(directory / "transport-errors.jsonl").rows:
        if error["status"] not in {500, 502, 503, 504} or error["failed_wire_attempt"] not in (1, 2, 3, 4):
            raise ValueError("Unexpected HTTP retry in the transport ledger")
        retry_events[error["body_sha256"]].append(error["local_event_unix_ns"])
    for event in ledger.log.rows:
        attempt, kind = event["attempt"], event["event"]
        if kind == "reserve":
            phase, slot, name, id_, fingerprint = expected[event["packet"]]
            actual = event["slot"], event["family"], event["id"], event["body_sha256"]
            if actual != (slot, name, id_, fingerprint) or attempt in pending:
                raise ValueError("The reservation does not match its frozen packet")
            pending[attempt] = event
        else:
            reserve = pending.pop(attempt)
            phase, slot, name, id_, _ = expected[reserve["packet"]]
            cost = Decimal(event["cost"])
            if not 0 <= cost <= Decimal(reserve["maximum"]):
                raise ValueError("A charge exceeded its request reserve")
            if kind == "response":
                response = event["response"]
                vote = hosted.validated_response(response, slot, [id_])
                fallback = vote is None
                if fallback:
                    vote = {id_: "K"}
                    exceptions[f"{phase}_advance_on_unusable_output"] += 1
                if (vote != event["votes"] or fallback != event["advance_on_unusable_output"]
                        or cost != Decimal(str(response["usage"]["cost"]))
                        or response["id"] in gen_ids or reserve["packet"] in completed):
                    raise ValueError("A raw response differs from the saved cost or vote, or repeats")
                gen_ids.add(response["id"])
                provider_times[phase].append(response["created"])
                completed.add(reserve["packet"])
                votes[phase, slot][name][id_] = vote[id_]
                for metric in ("prompt_tokens", "completion_tokens"):
                    tokens[phase, slot][metric] += response["usage"][metric]
            elif kind in {"reconciled", "uncharged"} and not cost:
                if kind == "reconciled" and "meter_after_pause" in event:
                    source_receipts = sum(costs.values(), Decimal(0))
                    delta = Decimal(event["meter_after_pause"]) - Decimal(event["meter_before_source"])
                    if phase != "source" or delta != source_receipts or delta != Decimal(event["known_source_receipts"]):
                        raise ValueError("The HTTP server error did not reconcile to exact key usage")
                exceptions[f"{phase}_{kind}"] += 1
            elif (kind == "charged_unreturned" and cost > 0
                  and cost == Decimal(event["key_usage_after"]) - Decimal(event["key_usage_before"])):
                exceptions[f"{phase}_{kind}"] += 1
            else:
                raise ValueError("Unknown or unverified settlement event")
            costs[phase, slot] += cost
            fingerprint = reserve["body_sha256"]
            if fingerprint in retry_events:
                retries = [stamp for stamp in retry_events[fingerprint] if
                           reserve["local_event_unix_ns"] < stamp < event["local_event_unix_ns"]]
                for stamp in retries:
                    retry_events[fingerprint].remove(stamp)
                exceptions[f"{phase}_server_error_retries"] += len(retries)
        if timing is not None:
            issued_before = event["local_event_unix_ns"] > timing["local_issued_unix_ns"]
            if issued_before != (phase == "target"):
                raise ValueError("An inference ledger event crossed the source issuance boundary")
    if pending or completed != expected.keys() or sum(costs.values()) != ledger.spent or any(retry_events.values()):
        raise ValueError("The study ledger is incomplete or does not match reconstructed costs")
    if timing is not None and max(provider_times["source"]) > min(provider_times["target"]):
        raise ValueError("Provider generation times place the target before the source finished")
    for (phase, slot), value in votes.items():
        if read(directory / f"{phase}-{slot}.json") != value:
            raise ValueError(f"Saved {phase}/{slot} votes differ from the raw receipts")
    return votes, costs, tokens, exceptions


def census_outcomes(design, votes, plan):
    outcomes = {}
    for family in design["target_bank"]:
        by_label = defaultdict(list)
        for row in design["frames"][family]["inputs"]:
            by_label[row["label"]].append(row["id"])
        for a, b in plan["pairs"]:
            first, second = votes["target", a][family], votes["target", b][family]
            advance, drop = (Counter((first[i], second[i]) for i in by_label[label])
                             for label in ("Keep", "Drop"))
            dd, dk, kd, kk = (advance[tuple(cell)] for cell in ("DD", "DK", "KD", "KK"))
            risk = Fraction(dd, dd + dk + kd + kk)
            gap = Fraction(dd, dd + dk) - Fraction(kd, kd + kk) if (dd + dk) and (kd + kk) else None
            band = Fraction(3, 100)
            dep = "inconclusive"
            if gap is not None and gap != band and gap != -band:
                if gap > band:
                    dep = "meaningful_positive_dependence"
                elif gap < -band:
                    dep = "meaningful_negative_dependence"
                else:
                    dep = "practically_independent"
            action = "abstain"
            if risk > Fraction(1, 20) or dep.startswith("meaningful_"):
                action = "reject"
            elif dep == "practically_independent":
                action = "admit"
            outcomes[family, a+b] = (action, dep, risk, gap, Fraction(drop["D", "D"], sum(drop.values())))
    return outcomes


def verify_study_statistics(design, votes, plan, results, issued):
    outcomes = census_outcomes(design, votes, plan)
    sample_families = set(design["target_sample"])
    observed = set()
    sample_groups = defaultdict(list)
    for row in results["comparisons"]:
        family, pair, arm = (row[k] for k in ("family", "pair", "arm"))
        identity = (family, pair, arm)
        if identity in observed:
            raise ValueError("A family/pair/source comparison was counted twice")
        observed.add(identity)
        action, dependence, risk, gap, work = outcomes[family, pair]
        if (row["target_action"] != action or row["target_dependence"] != dependence
                or not isclose(row["risk"], risk, abs_tol=1e-12)
                or (row["gap"] is None) != (gap is None)
                or (gap is not None and not isclose(row["gap"], gap, abs_tol=1e-12))
                or not isclose(row["target_expert_drop_exclusion"], work, abs_tol=1e-12)):
            raise ValueError("Independent target census calculation disagrees with a stored result")
        source = issued[pair][arm]
        if isinstance(source, dict):
            descriptor = source["independence_on_advances"]["status"]
            source_risk = source["metrics"]["both_drop"]["false_exclusion"]["status"]
            prediction = "abstain"
            if source_risk == "fail" or descriptor.startswith("meaningful_"):
                prediction = "reject"
            elif source_risk == "pass" and descriptor == "practically_independent":
                prediction = "admit"
            expected_dep = ("source_abstention" if descriptor == "inconclusive" else
                            "target_unresolved" if dependence == "inconclusive" else
                            "confirmed" if dependence == descriptor else "contradicted")
            if row["source_dependence"] != descriptor or row["dependence_transfer"] != expected_dep:
                raise ValueError("A directional dependence outcome was mislabeled")
        else:
            prediction = source
        expected_gate = ("source_abstention" if prediction == "abstain" else
                         "target_unresolved" if action == "abstain" else
                         f"{'correct' if prediction == action else 'false'}_{prediction}")
        if row["source_action"] != prediction or row["outcome"] != expected_gate:
            raise ValueError("A deployment action or transfer outcome was mislabeled")
        if family in sample_families:
            sample_groups[f"{arm}/{pair}"].append(row)
    if observed != {(family, pair, arm) for family, pair in outcomes for arm in issued[pair]}:
        raise ValueError("The results are missing a frozen family/pair/source comparison")

    for key, rows in sample_groups.items():
        actual = results["random_sample_pair_bounds"][key]
        calls = Counter(row["outcome"] for row in rows)
        expected = {"correct_decisive": calls["correct_admit"] + calls["correct_reject"]}
        if rows[0]["source_action"] == "admit":
            expected["false_admit"] = calls["false_admit"]
            expected["admit_unconfirmed"] = len(rows) - calls["correct_admit"]
        if rows[0].get("source_dependence", "inconclusive") != "inconclusive":
            expected["dependence_confirmed"] = sum(r["dependence_transfer"] == "confirmed" for r in rows)
        if {name: counts["count"] for name, counts in actual.items()} != expected:
            raise ValueError("Family-level transfer counts do not reproduce from the issued calls")
    by_group = [stats for pairs in (results["random_sample_pair_bounds"],
                                   results["random_sample_panel_bounds"]) for stats in pairs.values()]
    by_group += [results["paired_family_comparison"]]
    population, sample = len(design["target_bank"]), len(design["target_sample"])
    denominator = comb(population, sample)
    for stats in by_group:
        for row in (entry for entry in stats.values() if entry is not None):
            count = row["count"]
            eligible = []
            for total in range(population + 1):
                masses = [(total - skipped, comb(total, skipped) *
                           comb(population - total, population - sample - skipped))
                          for skipped in range(population - sample + 1)
                          if skipped <= total and population - sample - skipped <= population - total]
                tails = (sum(m for x, m in masses if x >= count), sum(m for x, m in masses if x <= count))
                if min(tails) * 20 >= denominator:
                    eligible.append(total)
            if ((row["sample"], row["bank_size"]) != (sample, population)
                    or row["lower_95_one_sided"] != min(eligible) / population
                    or row["upper_95_one_sided"] != max(eligible) / population):
                raise ValueError("A one-sided bound failed independent combinatorial inversion")


def verify(directory, source_only):
    plan, design = (read(directory / name) for name in ("protocol.json", "frames.json"))
    lock = read(directory / "run-lock.json")
    if (plan["frames_sha256"] != digest(directory / "frames.json")
            or lock["protocol_sha256"] != digest(directory / "protocol.json")
            or lock["runner_sha256"] != digest(Path(__file__).with_name("evaluate.py"))
            or lock["prompts"] != {slot: PROMPTS[slot] for slot in plan["models"]}
            or lock["routes"] != {slot: ROUTES[slot] for slot in plan["models"]}):
        raise ValueError("The archived design or route lock failed verification")
    settings = config("first", "second", "Protocol verification")
    thresholds = plan["design"]["thresholds"]
    tol = settings["independence_tolerance"]
    if (thresholds["shared_miss_limit"] != settings["rate_limits"]["both_drop"]["false_exclusion"]
            or thresholds["practical_dependence_gap_band"] != [-tol, tol] or settings["alpha"] != .05):
        raise ValueError("The certifier settings differ from the frozen study thresholds")
    dependencies = read(directory / "replay-dependencies.json")["sha256"]
    for file, fingerprint in dependencies.items():
        if digest(TRANSFER.parents[1] / file) != fingerprint:
            raise ValueError(f"A replay dependency changed: {file}")
    check_design(design)
    with patch.dict(hosted.PANEL, {"models": ROUTES}):
        votes, costs, tokens, exceptions = check_receipts(directory, design, plan, source_only)
    total = sum(costs.values())
    prior = Decimal(read(OLD_RUN / "results.json")["usage"]["all_project_cost_usd"])
    prior += sum(StudyLedger(folder / "packets.jsonl", prior).spent for folder in (PILOT, STRICT_PILOT))
    if total > Decimal(plan["local_cap_usd"]) or total + prior > Decimal("20.00"):
        raise ValueError("The verified charges exceed an approved cap")
    if not source_only:
        verify_study_statistics(design, votes, plan, read(directory / "results.json"),
                                read(directory / "issued.json")["certificates"])
        original = digest(directory / "results.json")
        issue(directory, design, plan)
        analyze(directory, design, plan)
        if digest(directory / "results.json") != original:
            raise ValueError("Certificate and analysis replay changed the results")
    packets = {"/".join(k): sum(map(len, v.values())) for k, v in votes.items()}
    route_costs = {"/".join(k): str(v) for k, v in costs.items()}
    route_tokens = {"/".join(k): dict(v) for k, v in tokens.items()}
    if not source_only:
        freeze_or_verify(directory / "verified.json", {"packets": packets, "route_cost_usd": route_costs,
                         "tokens": route_tokens, "transport_outcomes": dict(exceptions),
                         "ledger_sha256": digest(directory / "packets.jsonl"), "result_sha256": original,
                         "study_cost_usd": str(total), "project_cost_usd": str(total + prior)})
    print("Verified packet count:", sum(packets.values()))
    print("Verified route costs USD:", route_costs)
    print("Verified token counts:", route_tokens)
    print("Verified transport outcomes:", dict(exceptions))
    print("Verified study and cumulative costs USD:", total, total + prior)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    verify(args.run, args.source_only)
