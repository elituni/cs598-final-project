"""Issue frozen source certificates, then score transfer on independent review families."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
import json
from math import comb
from pathlib import Path
import signal
from threading import Event
import time
from unittest.mock import patch
from urllib.error import HTTPError

from pilot import (MODELS, OLD_RUN, PILOT, PROTOCOL, STRICT_MODELS, STRICT_PILOT, STRICT_PROMPT,
                   StudyLedger, digest, freeze_or_verify, hosted, read, score)
from study import certificate_action, config, decision_outcome, srs, weighted_certificate

ROUTES = hosted.PANEL["models"] | MODELS | STRICT_MODELS
PROMPTS = {slot: STRICT_PROMPT if slot in STRICT_MODELS else hosted.PANEL["system_prompt"] for slot in ROUTES}
STOP = Event()
RETRYABLE_SERVER_ERRORS = {500, 502, 503, 504}
SERVER_RETRY_DELAYS = (2, 4, 8)


class Paused(Exception):
    pass


class TransferLedger(StudyLedger):
    def append(self, values):
        super().append(values | {"local_event_unix_ns": time.time_ns()})

    def reserve(self, packet, maximum, details):
        if STOP.is_set():
            raise Paused
        return super().reserve(packet, maximum, details)

    def verify_account(self, key, cap, earlier_responses):
        local = self.previous_study_cost + self.spent
        # Individual receipts may carry sub-nanodollar amounts. The dedicated-key
        # meter gives nine decimal places and can differ by accumulated rounding.
        receipts = earlier_responses + sum(row["event"] == "response" for row in self.log.rows)
        tolerance = Decimal(receipts + 1) * Decimal("0.000000001")
        allowed = Decimal(PROTOCOL["total_budget_usd"])
        for attempt in range(12):
            account = hosted.api("/key", key)["data"]
            if account.get("is_free_tier") or account.get("limit") is None or account["limit"] > allowed:
                raise ValueError("The study needs the funded dedicated key at the approved limit")
            usage = Decimal(str(account["usage"]))
            if usage >= local - tolerance or STOP.is_set() or attempt == 11:
                break
            STOP.wait(15)
        if STOP.is_set():
            raise Paused
        if self.previous_study_cost + cap > allowed or max(local, usage) > allowed:
            raise ValueError("The approved total or expanded inference cap would be exceeded")
        if self.active:
            raise ValueError("Interrupted requests require exact receipt or dedicated-key reconciliation")
        if abs(usage - local) > tolerance:
            raise ValueError("Dedicated-key usage differs materially from the settled raw receipts")
        print("Account checked. Receipt total USD", local, "meter USD", usage, flush=True)


def labels_and_votes(frame, first, second, ids, use_population):
    reference = {r["id"]: r["label"] for r in frame["inputs"]}
    observed = Counter(reference.values())
    population = frame["population_counts"] if use_population else dict(observed)
    return reference, first, second, {"kind": "paired_srs", "population": population, "selected_ids": ids}


def stored_votes(out, phase, plan):
    return {slot: read(out / f"{phase}-{slot}.json") for slot in plan["models"]}


def normalized(value):
    return json.loads(json.dumps(value, default=float))


def issue(out, design, plan):
    source_votes = stored_votes(out, "source", plan)
    certificates = {}
    for a, b in plan["pairs"]:
        settings = config(a, b, "Frozen transfer source archives")
        frames = {}
        for arm, families in design["source_samples"].items():
            frames[arm] = {name: labels_and_votes(design["frames"][name], source_votes[a][name],
                                                 source_votes[b][name], ids, True)
                           for name, ids in families.items()}
        anchor, = frames["single"]
        single = srs(*frames["single"][anchor], settings)
        mixed = weighted_certificate(frames["four"], settings)
        # The scope of this sensitivity certificate is explicitly the scored anchor subset.
        f = design["frames"][anchor]
        finite = srs(*labels_and_votes(f, source_votes[a][anchor], source_votes[b][anchor],
                     [r["id"] for r in f["inputs"]], False), settings | {"scope": "Scored anchor subframe"})
        per_review = Counter(certificate_action(cert) for cert in mixed["per_review"].values())
        majority = next((a for a in ("admit", "reject") if per_review[a] >= 3), "abstain")
        candidate = design["candidate_source"]
        c = design["frames"][candidate]
        candidate_cert = srs(*labels_and_votes(c, source_votes[a][candidate], source_votes[b][candidate],
                           [r["id"] for r in c["inputs"]], True), settings | {"scope": "Prespecified admission lead"})
        certificates[a+b] = {"single": single, "four": mixed, "anchor_subframe": finite,
                             "admission_lead": candidate_cert, "majority": majority}
    sealed = {"certificates": certificates,
              "source_vote_sha256": {slot: digest(out / f"source-{slot}.json") for slot in plan["models"]}}
    freeze_or_verify(out / "issued.json", normalized(sealed))
    timing = out / "issuance-timing.json"
    if not timing.exists():
        if any(out.glob("target-*.json")):
            raise ValueError("Issuance must be recorded before holdout scoring")
        freeze_or_verify(timing, {"issued_sha256": digest(out / "issued.json"),
                                  "local_issued_unix_ns": time.time_ns()})
    print("Issued before holdout", {p: {a: certificate_action(c) if isinstance(c, dict) else c
                                        for a, c in arms.items()} for p, arms in certificates.items()})


def dependence_outcome(source, target):
    if source == "inconclusive":
        return "source_abstention"
    if target == "inconclusive":
        return "target_unresolved"
    return "confirmed" if source == target else "contradicted"


def bounds(observed, sample, population, alpha=.05):
    """Invert exact hypergeometric tails for one binary family-level endpoint."""
    norm = comb(population, sample)

    def tail(k, low, high):
        return sum(comb(k, x) * comb(population - k, sample - x)
                   for x in range(max(low, sample + k - population), min(high, k, sample) + 1)) / norm

    lower = next(k for k in range(population + 1) if tail(k, observed, sample) >= alpha)
    upper = next(k for k in range(population, -1, -1) if tail(k, 0, observed) >= alpha)
    return {"count": observed, "sample": sample, "bank_size": population,
            "lower_95_one_sided": lower / population, "upper_95_one_sided": upper / population}


def contains(source, target):
    interval, estimate = source["interval"], target["estimate"]
    return None if interval is None or estimate is None else interval[0] <= estimate <= interval[1]


def compare_designs(design, target_votes, source_certificates, plan):
    comparisons = []
    for name in design["target_bank"]:
        frame = design["frames"][name]
        for a, b in plan["pairs"]:
            admissions = source_certificates[a+b]
            target = srs(*labels_and_votes(frame, target_votes[a][name], target_votes[b][name],
                          [r["id"] for r in frame["inputs"]], True), config(a, b, name))
            target_action = certificate_action(target)
            target_gap = target["independence_on_advances"]
            target_risk = target["metrics"]["both_drop"]["false_exclusion"]
            for arm, source in admissions.items():
                common = {"family": name, "pair": a+b, "arm": arm, "target_action": target_action,
                          "target_dependence": target_gap["status"], "risk": target_risk["estimate"],
                          "gap": target_gap["estimate"],
                          "target_expert_drop_exclusion": 1-target["metrics"]["both_drop"]["false_advance"]["estimate"],
                          "source_action": source if arm == "majority" else
                          certificate_action(source)}
                common["outcome"] = decision_outcome(common["source_action"], target_action)
                if arm != "majority":
                    gap = source["independence_on_advances"]
                    common |= {"source_dependence": gap["status"],
                               "dependence_transfer": dependence_outcome(gap["status"], target_gap["status"]),
                               "gap_contained": contains(gap, target_gap), "risk_contained": contains(
                                   source["metrics"]["both_drop"]["false_exclusion"], target_risk)}
                comparisons.append(common)
    return comparisons


def analyze(out, design, plan):
    issued = read(out / "issued.json")["certificates"]
    comparisons = compare_designs(design, stored_votes(out, "target", plan), issued, plan)
    breakdown = defaultdict(Counter)
    keyed = defaultdict(list)
    panel = defaultdict(list)
    primary = set(design["target_sample"])
    for row in comparisons:
        key = f"{row['arm']}/{row['pair']}"
        if row["family"] in primary:
            keyed[key].append(row)
            panel[row["arm"], row["family"]].append(row)
        breakdown[key][row["outcome"]] += 1
        if "dependence_transfer" in row:
            breakdown[key]["dependence_" + row["dependence_transfer"]] += 1
    inference = {}
    for key, rows in keyed.items():
        counts = {"correct_decisive": sum(r["outcome"] in ("correct_admit", "correct_reject") for r in rows)}
        if rows[0]["source_action"] == "admit":
            counts |= {"false_admit": sum(r["outcome"] == "false_admit" for r in rows),
                       "admit_unconfirmed": sum(r["outcome"] != "correct_admit" for r in rows)}
        if rows[0].get("source_dependence", "inconclusive") != "inconclusive":
            counts["dependence_confirmed"] = sum(r["dependence_transfer"] == "confirmed" for r in rows)
        inference[key] = {metric: bounds(n, len(rows), len(design["target_bank"])) for metric, n in counts.items()}
    family_votes = {}
    for arm in ("single", "four"):
        outcomes = [panel[arm, name] for name in design["target_sample"]]
        counters = {"any_false_admission": sum(any(r["outcome"] == "false_admit" for r in rows) for rows in outcomes),
                    "any_correct_admission": sum(any(r["outcome"] == "correct_admit" for r in rows) for rows in outcomes),
                    "any_contradicted_dependence": sum(any(r["source_dependence"].startswith("meaningful_")
                                                       and r["dependence_transfer"] == "contradicted"
                                                       for r in rows) for rows in outcomes)}
        if not any(r["source_action"] == "admit" for rows in outcomes for r in rows):
            counters["any_false_admission"] = None
        family_votes[arm] = {metric: bounds(n, len(outcomes), len(design["target_bank"])) if n is not None else None
                             for metric, n in counters.items()}
    wins = 0
    losses = 0
    for name in design["target_sample"]:
        single, four = (sum(r["outcome"] in ("correct_admit", "correct_reject") for r in panel[arm, name])
                        for arm in ("single", "four"))
        wins += four > single
        losses += four < single
    paired = {"four_source_wins": bounds(wins, len(primary), len(design["target_bank"])),
              "four_source_losses": bounds(losses, len(primary), len(design["target_bank"]))}
    anchors = [row for row in comparisons if row["arm"] == "single"]
    baselines = {pair: dict(Counter((row["target_action"], row["target_dependence"]) for row in anchors
                                   if row["pair"] == pair and row["family"] in primary))
                 for pair in sorted({row["pair"] for row in anchors})}
    target_tables = {pair: [{"target_action": action, "target_dependence": gap, "count": count}
                            for (action, gap), count in sorted(cells.items())]
                     for pair, cells in baselines.items()}
    freeze_or_verify(out / "results.json", normalized({"comparisons": comparisons, "full_bank_counts": breakdown,
                     "random_sample_pair_bounds": inference, "random_sample_panel_bounds": family_votes,
                     "paired_family_comparison": paired, "random_sample_constant_baselines": target_tables}))
    print(dict(breakdown))


def paid(out, phase, design, plan):
    if phase == "target" and not (out / "issued.json").is_file():
        raise ValueError("Issue all source certificates before any target requests")
    if phase == "target":
        sealed = read(out / "issued.json")
        timing = read(out / "issuance-timing.json")
        if timing["issued_sha256"] != digest(out / "issued.json") or timing["local_issued_unix_ns"] > time.time_ns():
            raise ValueError("Source issuance seal or timestamp is invalid")
        hashes = {slot: digest(out / f"source-{slot}.json") for slot in plan["models"]}
        if sealed["source_vote_sha256"] != hashes:
            raise ValueError("Source evidence changed after issuance")
    previous = Decimal(read(OLD_RUN / "results.json")["usage"]["all_project_cost_usd"])
    earlier_responses = 0
    for directory in (PILOT, STRICT_PILOT):
        pilot_ledger = StudyLedger(directory / "packets.jsonl", previous)
        if pilot_ledger.active:
            raise ValueError("Settle the development reservations first")
        previous += pilot_ledger.spent
        earlier_responses += sum(row["event"] == "response" for row in pilot_ledger.log.rows)
    ledger = TransferLedger(out / "packets.jsonl", previous)
    from pilot import validate_text_route, TRANSFER
    key = (TRANSFER.parent / "OPENROUTER_API_KEY").read_text().strip()
    group = design["source"] if phase == "source" else design["target_sample"] + design["target_reserve"]
    configured = {slot: route | {"transfer_prompt": PROMPTS[slot]} for slot, route in ROUTES.items()}
    build_request = hosted.body_for
    api_request = hosted.api
    transport_errors = hosted.Ledger(out / "transport-errors.jsonl")

    def model_body(model, criteria, records):
        body = json.loads(build_request(model, criteria, records))
        body["messages"][0]["content"] = model["transfer_prompt"]
        return hosted.canonical(body)

    def retry_server_errors(path, auth=None, body=None):
        if path != "/chat/completions":
            return api_request(path, auth, body)
        for retry in range(len(SERVER_RETRY_DELAYS) + 1):
            try:
                return api_request(path, auth, body)
            except HTTPError as error:
                if error.code not in RETRYABLE_SERVER_ERRORS:
                    raise
                with ledger.lock:
                    transport_errors.append({"body_sha256": hosted.sha256(body).hexdigest(),
                        "status": error.code, "failed_wire_attempt": retry + 1,
                        "local_event_unix_ns": time.time_ns()})
                if retry == len(SERVER_RETRY_DELAYS):
                    raise
                # The non-streaming text request returned an HTTP server error
                # without a generation. Keep its original budget reserve for retry.
                time.sleep(SERVER_RETRY_DELAYS[retry])

    with (patch.dict(PROTOCOL, {"evaluation_budget_usd": plan["local_cap_usd"]}),
          patch.dict(hosted.PANEL, {"models": configured}), patch.object(hosted, "body_for", model_body),
          patch.object(hosted, "api", retry_server_errors)):
        ledger.verify_account(key, Decimal(plan["local_cap_usd"]), earlier_responses)
        def run_slot(slot):
            if STOP.is_set():
                raise Paused
            model = configured[slot]
            endpoint, = [e for e in hosted.api("/models/" + model["id"] + "/endpoints")["data"]["endpoints"]
                         if e["tag"] == model["tag"] and e["status"] == 0]
            validate_text_route(model, endpoint)
            result = score(key, ledger, slot, endpoint, design, group)
            freeze_or_verify(out / f"{phase}-{slot}.json", result)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_slot, plan["models"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "issue", "target", "analyze"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    directory = args.run
    spec = read(directory / "protocol.json")
    frames = read(directory / "frames.json")
    if spec["frames_sha256"] != digest(directory / "frames.json"):
        raise ValueError("Transfer frames differ from the protocol")
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_or_verify(directory / "run-lock.json", {"protocol_sha256": digest(directory / "protocol.json"),
                         "runner_sha256": digest(Path(__file__)),
                         "prompts": {slot: PROMPTS[slot] for slot in spec["models"]},
                         "routes": {slot: ROUTES[slot] for slot in spec["models"]}})
        if args.phase in ("source", "target"):
            signal.signal(signal.SIGINT, lambda *_: STOP.set())
            signal.signal(signal.SIGTERM, lambda *_: STOP.set())
            try:
                paid(directory, args.phase, frames, spec)
            except Paused:
                unsettled = TransferLedger(directory / "packets.jsonl", Decimal(0)).active
                print("Paused after draining live requests. Open reservations:", len(unsettled), flush=True)
        elif args.phase == "issue":
            issue(directory, frames, spec)
        else:
            analyze(directory, frames, spec)
