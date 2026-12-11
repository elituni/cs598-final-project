"""Run the two staged confirmatory inference phases from a locked archive manifest."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import socket
import sys
from threading import Lock
import time
from urllib.error import HTTPError, URLError

HERE = Path(__file__).resolve().parent
T11 = HERE.parent
sys.path.insert(0, str(T11))
import hosted
from study import digest, read, write

PROTOCOL = read(HERE / "confirmatory_protocol.json")


def policy(vote, id_, threshold):
    marker = PROTOCOL["policy_seed"] + "/" + id_
    fraction = int.from_bytes(sha256(marker.encode()).digest()[:8], "big") / (1 << 64)
    return "D" if vote == "D" and fraction < threshold else "K"


def target_design(manifest, votes):
    candidates = {}
    missed = {}
    for name in manifest["target_bank"]:
        keep = [r["id"] for r in manifest["frames"][name]["inputs"] if r["label"] == "Keep"]
        first = votes[name]
        missed[name] = {}
        for fraction in PROTOCOL["policy_keep_drop_fractions"]:
            misses = sum(policy(first[id_], id_, fraction) == "D" for id_ in keep)
            missed[name][str(fraction)] = misses
            if (name not in candidates and PROTOCOL["min_reviewer1_misses"] <= misses
                    and misses / len(keep) <= PROTOCOL["max_reviewer1_miss_rate"]):
                candidates[name] = fraction
    count = len(candidates)
    if count < PROTOCOL["minimum_eligible_bank"]:
        raise ValueError(f"Reviewer 1 qualified only {count} families for the preregistered target bank")
    sample = Random(PROTOCOL["target_seed"]).sample(sorted(candidates), PROTOCOL["target_families"])
    return {"eligible_count": count, "policies": candidates, "miss_counts_by_policy": missed,
            "target_families": sample}


def source_design(manifest):
    rng = Random(PROTOCOL["target_seed"] + 1)
    selection = {}
    for designation, names in (("single", manifest["source"][:1]), ("four", manifest["source"])):
        selection[designation] = {}
        for name in names:
            population = manifest["frames"][name]["inputs"]
            ids = []
            for label, total in (("Keep", PROTOCOL["source_matched_advances_per_arm"]),
                                 ("Drop", PROTOCOL["source_matched_drops_per_arm"])):
                item_ids = sorted(r["id"] for r in population if r["label"] == label)
                ids.extend(rng.sample(item_ids, total // len(names)))
            selection[designation][name] = ids
    return selection


class StudyLedger:
    def __init__(self, path, baseline):
        self.log = hosted.Ledger(path)
        self.previous_study_cost = baseline
        self.lock = Lock()
        self.spent, _ = self.log.totals()
        self.spent += sum((Decimal(row["cost"]) for row in self.log.rows
                           if row["event"] == "charged_unreturned"), Decimal(0))
        self.active = {}
        self.responses = {}
        self.attempts = Counter()
        reserves = {}
        unresolved_votes = {}
        statuses = {"response", "reconciled", "uncharged", "charged_unreturned"}
        done = {row["attempt"] for row in self.log.rows if row["event"] in statuses}
        for row in self.log.rows:
            if row["event"] == "reserve":
                reserves[row["attempt"]] = row
                self.attempts[row["packet"]] += 1
                if row["attempt"] not in done:
                    self.active[row["attempt"]] = Decimal(row["maximum"])
            elif row["event"] == "response" and row.get("votes"):
                self.responses[row["packet"]] = row["votes"]
            elif row["event"] == "response" and not row.get("fatal"):
                unresolved_votes[row["packet"]] = {reserves[row["attempt"]]["id"]: "K"}
        # The first transport version retried format failures. Its successful receipts stay authoritative.
        for packet, fallback in unresolved_votes.items():
            self.responses.setdefault(packet, fallback)

    def append(self, values):
        self.log.append(values)

    def verify_account(self, key):
        allowed = Decimal(PROTOCOL["total_budget_usd"])
        cap = Decimal(PROTOCOL["evaluation_budget_usd"])
        account = hosted.api("/key", key)["data"]
        if account.get("is_free_tier") or account.get("limit") is None or account["limit"] > allowed:
            raise ValueError("The study needs the funded dedicated key with the approved limit")
        total = self.previous_study_cost + self.spent
        if max(Decimal(str(account["usage"])), total) + cap > allowed:
            raise ValueError("Existing project usage plus the full study reserve would exceed the cap")
        if self.active:
            for _ in range(10):
                if Decimal(str(account["usage"])) >= total:
                    break
                time.sleep(20)
                account = hosted.api("/key", key)["data"]
            usage = Decimal(str(account["usage"]))
            if usage == total:
                for attempt in list(self.active):
                    self.append({"event": "reconciled", "attempt": attempt, "cost": "0"})
                    del self.active[attempt]
            elif len(self.active) == 1 and 0 < usage - total <= next(iter(self.active.values())):
                # A disconnected response can still be charged. Confirm the settled account total
                # before recording that cost. No vote can be recovered from the charge itself.
                time.sleep(15)
                confirmed = Decimal(str(hosted.api("/key", key)["data"]["usage"]))
                if confirmed != usage:
                    raise ValueError("The dedicated key usage is still changing")
                attempt, = self.active
                cost = usage - total
                self.append({"event": "charged_unreturned", "attempt": attempt, "cost": str(cost),
                             "key_usage_before": str(total), "key_usage_after": str(usage)})
                self.spent += cost
                del self.active[attempt]
                print("Recorded a paid request without a returned vote. Study USD", self.spent, flush=True)
            else:
                raise ValueError("Interrupted requests cannot be reconciled against exact account usage")

    def reserve(self, packet, maximum, details):
        with self.lock:
            if packet in self.responses:
                return None
            if self.attempts[packet] >= 5:
                raise ValueError(f"Transport retry limit reached for {details['family']} / {details['slot']}")
            if self.spent + sum(self.active.values(), Decimal(0)) + maximum > Decimal(PROTOCOL["evaluation_budget_usd"]):
                raise ValueError("Full study reservation would exceed the local study cap")
            self.attempts[packet] += 1
            attempt = f"{packet}/{self.attempts[packet]}"
            self.append(details | {"event": "reserve", "packet": packet, "attempt": attempt,
                                   "maximum": str(maximum)})
            self.active[attempt] = maximum
            return attempt

    def finish(self, packet, attempt, result, elapsed, slot, ids):
        cost = Decimal(str(result["usage"]["cost"]))
        with self.lock:
            billed = {"event": "response", "packet": packet, "attempt": attempt, "slot": slot,
                      "cost": str(cost), "elapsed_seconds": elapsed, "response": result}
            try:
                votes = hosted.validated_response(result, slot, ids)
            except (KeyError, TypeError, ValueError) as error:
                self.append(billed | {"fatal": str(error)})
                raise
            if cost > self.active[attempt]:
                self.append(billed | {"fatal": "Reservation exceeded"})
                raise ValueError("Provider billed above the reserved maximum")
            fallback = votes is None
            if fallback:
                votes = dict.fromkeys(ids, "K")
            self.append(billed | {"votes": votes, "advance_on_unusable_output": fallback})
            self.spent += cost
            del self.active[attempt]
            if votes:
                self.responses[packet] = votes
            return votes

    def uncharged(self, attempt, status):
        with self.lock:
            self.append({"event": "uncharged", "attempt": attempt, "reason": status, "cost": "0"})
            del self.active[attempt]


def get_batches(manifest, families, slot):
    for name in families:
        case = manifest["frames"][name]
        criteria = f"Review: {case['title']}\nEligibility criteria: {case['criteria']}"
        for record in case["inputs"]:
            payload = hosted.body_for(hosted.PANEL["models"][slot], criteria, [record])
            fingerprint = sha256(payload).hexdigest()
            packet = sha256(hosted.canonical([slot, name, fingerprint])).hexdigest()
            yield packet, name, record["id"], payload, fingerprint


def score(key, ledger, slot, endpoint, manifest, families):
    model = hosted.PANEL["models"][slot]
    maximum = hosted.price(model, endpoint["context_length"], hosted.MAX_OUTPUT)
    gate = Lock()
    next_call = 0.0
    base_pacing = .30
    pacing = base_pacing
    responses_since_throttle = 0

    def send(args):
        nonlocal next_call, pacing, responses_since_throttle
        packet, family, id_, body, fingerprint = args
        while packet not in ledger.responses:
            with gate:
                time.sleep(max(0, next_call - time.monotonic()))
                next_call = time.monotonic() + pacing
            details = {"slot": slot, "family": family, "id": id_, "body_sha256": fingerprint}
            attempt = ledger.reserve(packet, maximum, details)
            if attempt is None:
                break
            start = time.monotonic()
            try:
                response = hosted.api("/chat/completions", key, body)
            except HTTPError as error:
                if error.code != 429:
                    raise
                ledger.uncharged(attempt, "OpenRouter HTTP 429 before a generation was returned")
                delay = error.headers.get("Retry-After", "")
                if delay.isdecimal() and int(delay) > 300:
                    raise
                with gate:
                    next_call = max(next_call, time.monotonic() + max(45, int(delay) if delay.isdecimal() else 0))
                    pacing = max(pacing, 1.10)
                    responses_since_throttle = 0
                continue
            except URLError as error:
                if not isinstance(error.reason, socket.gaierror) or error.reason.errno != socket.EAI_AGAIN:
                    raise
                ledger.uncharged(attempt, "Temporary DNS failure before connecting")
                with gate:
                    next_call = max(next_call, time.monotonic() + 30)
                continue
            ledger.finish(packet, attempt, response, round(time.monotonic() - start, 3), slot, [id_])
            if pacing > base_pacing:
                with gate:
                    responses_since_throttle += 1
                    if responses_since_throttle >= 30:
                        pacing = max(base_pacing, pacing / 2)
                        responses_since_throttle = 0
        return family, id_, ledger.responses[packet][id_]

    result = {name: {} for name in families}
    rows = list(get_batches(manifest, families, slot))
    with ThreadPoolExecutor(max_workers=PROTOCOL["inference_concurrency"]) as pool:
        for start in range(0, len(rows), 12):
            for family, id_, vote in pool.map(send, rows[start:start + 12]):
                result[family][id_] = vote
            if (start + 12) % 120 == 0 or start + 12 >= len(rows):
                print(slot, min(start + 12, len(rows)), "of", len(rows), "study USD", ledger.spent, flush=True)
    return result


def freeze_or_verify(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Locked study material changed: {path.name}")
    else:
        write(path, data)


def run(directory, manifest_path, phase):
    directory.mkdir(exist_ok=True)
    manifest = read(manifest_path)
    key = (os.environ.get("OPENROUTER_API_KEY") or (T11 / "OPENROUTER_API_KEY").read_text()).strip()
    prior = hosted.Ledger(T11 / "hosted-output/packets.jsonl").totals()
    dev = hosted.Ledger(HERE / "recall-development/packets.jsonl").totals()
    if prior[1] or dev[1]:
        raise ValueError("Earlier development requests have unexplained reservations")
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_or_verify(directory / "plan.json", {"protocol": PROTOCOL,
                         "frames_sha256": digest(manifest_path), "runner_sha256": digest(Path(__file__)),
                         "api_prompt": hosted.PANEL["system_prompt"],
                         "api_routes": {slot: hosted.PANEL["models"][slot] for slot in
                                        (PROTOCOL["reviewer1"], PROTOCOL["reviewer2"])}})
        ledger = StudyLedger(directory / "packets.jsonl", prior[0] + dev[0])
        if any(row.get("fatal") for row in ledger.log.rows):
            raise ValueError("A provider receipt requires review")
        ledger.verify_account(key)
        routes = hosted.get_endpoints()
        first = PROTOCOL["reviewer1"]
        second = PROTOCOL["reviewer2"]
        if phase == "reviewer1":
            votes = score(key, ledger, first, routes[first], manifest, sorted(manifest["frames"]))
            freeze_or_verify(directory / "reviewer1.json", votes)
            design = target_design(manifest, votes)
            freeze_or_verify(directory / "selection.json", design)
            freeze_or_verify(directory / "source-samples.json", source_design(manifest))
            print("Eligible families", design["eligible_count"], "sampled", len(design["target_families"]))
        if phase == "source":
            if not (directory / "selection.json").is_file():
                raise ValueError("Freeze the random held-out draw before starting Reviewer 2")
            votes = score(key, ledger, second, routes[second], manifest, manifest["source"])
            freeze_or_verify(directory / "source-reviewer2.json", votes)
        if phase == "target":
            if not (directory / "issued.json").is_file():
                raise ValueError("Issue the predeployment source certificates before scoring Reviewer 2 on targets")
            selection = read(directory / "selection.json")
            votes = score(key, ledger, second, routes[second], manifest, selection["target_families"])
            freeze_or_verify(directory / "target-reviewer2.json", votes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reviewer1", "source", "target"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.directory, args.manifest, args.phase)


if __name__ == "__main__":
    main()
