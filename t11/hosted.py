"""Run the frozen T11 OpenRouter panel and resume from billed, validated responses."""
import argparse
from collections import Counter
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import monotonic
from urllib.parse import quote
from urllib.request import Request, urlopen

from study import (ARCHIVE, MODELS, digest, directory_hashes, evaluate, issue, load_review,
                   lock_source, read, write)

HERE = Path(__file__).resolve().parent
PANEL = read(HERE / "panel.json")
BASE_URL = "https://openrouter.ai/api/v1"
CAP = Decimal(PANEL["pilot_cap_usd"])
MAX_OUTPUT = PANEL["max_completion_tokens"]
MILLION = Decimal(1_000_000)


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()


def api(path, key=None, body=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    with urlopen(Request(BASE_URL + path, data=body, headers=headers), timeout=90) as response:
        return json.load(response, parse_float=Decimal)


def price(model, prompt_tokens, completion_tokens):
    return (Decimal(model["prompt_ceiling"]) * prompt_tokens +
            Decimal(model["completion_ceiling"]) * completion_tokens) / MILLION


def validate_endpoint(model, record):
    required = {"max_tokens", "temperature"}
    if model["disable_reasoning"]:
        required.add("reasoning")
    if record["status"] != 0 or not required <= set(record["supported_parameters"]):
        raise ValueError(f"Unavailable route or settings: {model['tag']}")
    pricing = record["pricing"]
    extra_prices = {key for key, value in pricing.items() if Decimal(str(value)) and key not in
                    ("prompt", "completion", "input_cache_read", "discount")}
    if (extra_prices or Decimal(pricing["prompt"]) * MILLION > Decimal(model["prompt_ceiling"])
            or Decimal(pricing["completion"]) * MILLION > Decimal(model["completion_ceiling"])):
        raise ValueError(f"Route exceeds the frozen price ceilings: {model['tag']}")
    if record["max_completion_tokens"] and record["max_completion_tokens"] < MAX_OUTPUT:
        raise ValueError(f"Route cannot support the frozen completion cap: {model['tag']}")


def get_endpoints():
    endpoints = {}
    for slot, model in PANEL["models"].items():
        response = api("/models/" + model["id"] + "/endpoints")["data"]
        record, = [row for row in response["endpoints"] if row["tag"] == model["tag"]]
        validate_endpoint(model, record)
        endpoints[slot] = record
    return endpoints


def body_for(model, criteria, inputs):
    reports = [{key: row[key] for key in ("id", "title", "abstract")} for row in inputs]
    contents = canonical({"criteria": criteria, "reports_in_order": reports}).decode()
    provider = {"only": [model["tag"]], "order": [model["tag"]], "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {"prompt": float(model["prompt_ceiling"]),
                              "completion": float(model["completion_ceiling"]), "request": 0}}
    body = {"model": model["id"], "messages": [{"role": "system", "content": PANEL["system_prompt"]},
                                             {"role": "user", "content": contents}],
            "temperature": 0, "max_tokens": MAX_OUTPUT, "provider": provider,
            "usage": {"include": True}}
    if model["disable_reasoning"]:
        body["reasoning"] = {"enabled": False}
    return canonical(body)


def parsed_votes(output, ids):
    if not isinstance(output, str) or not re.fullmatch(r"[AD](?:[ \t\r\n]+[AD])*", output.strip()):
        return None
    votes = output.split()
    if len(votes) != len(ids):
        return None
    return {record: ("K" if vote == "A" else "D") for record, vote in zip(ids, votes)}


def validated_response(response, slot, ids):
    usage = response["usage"]
    cost = Decimal(str(usage["cost"]))
    expected = PANEL["models"][slot]
    if (not response.get("id") or response.get("model") != expected["id"] or
            response.get("provider") != expected["provider"]):
        raise ValueError("Generation identity differs from the pinned route")
    if (not cost.is_finite() or cost < 0 or
            any(type(usage[key]) is not int or usage[key] < 0
                for key in ("prompt_tokens", "completion_tokens")) or
            usage["completion_tokens"] > MAX_OUTPUT or
            cost > price(expected, usage["prompt_tokens"], usage["completion_tokens"]) or
            usage.get("is_byok")):
        raise ValueError("Unexpected billed cost or tokens")
    choice, = response["choices"]
    message = choice["message"]
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    if reasoning_tokens or message.get("reasoning") or message.get("reasoning_details"):
        raise ValueError("Route produced reasoning with a verdict-only request")
    return parsed_votes(message.get("content"), ids) if choice.get("finish_reason") == "stop" else None


class Ledger:
    def __init__(self, path):
        self.path = path
        self.rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def append(self, row):
        with self.path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows.append(row)

    def totals(self):
        reservations = {r["attempt"]: Decimal(r["maximum"]) for r in self.rows if r["event"] == "reserve"}
        settled = {r["attempt"]: Decimal(r["cost"]) for r in self.rows
                   if r["event"] in ("response", "reconciled")}
        return sum(settled.values(), Decimal(0)), sum(
            (cost for attempt, cost in reservations.items() if attempt not in settled), Decimal(0))

    def reconcile_one_uncharged_attempt(self, account_usage):
        """Settle a single interrupted attempt when a dedicated key's usage matches the ledger."""
        spent, pending = self.totals()
        settled = {row["attempt"] for row in self.rows if row["event"] in ("response", "reconciled")}
        interruptions = [row for row in self.rows
                         if row["event"] == "reserve" and row["attempt"] not in settled]
        if len(interruptions) != 1 or not pending or account_usage != spent:
            raise ValueError("Could not confirm a single uncharged interruption")
        attempt = interruptions[0]
        self.append({"event": "reconciled", "attempt": attempt["attempt"], "packet": attempt["packet"],
                     "stage": attempt["stage"], "slot": attempt["slot"], "cost": "0",
                     "reason": "Dedicated key cumulative usage matched the settled local ledger",
                     "observed_key_usage": str(account_usage)})

    def request(self, key, endpoint, slot, criteria, records, name):
        model = PANEL["models"][slot]
        body = body_for(model, criteria, records)
        ids = [record["id"] for record in records]
        body_sha = sha256(body).hexdigest()
        packet = sha256(canonical([name, slot, body_sha])).hexdigest()
        for row in self.rows:
            if row.get("packet") != packet or row["event"] != "response":
                continue
            if row.get("fatal"):
                raise ValueError(f"Unresolved provider mismatch in {name} / {slot}")
            if row.get("votes"):
                return row["votes"]
        attempts = sum(row["event"] == "reserve" and row["packet"] == packet for row in self.rows)
        for number in range(attempts, PANEL["max_attempts_per_packet"]):
            maximum = price(model, endpoint["context_length"], MAX_OUTPUT)
            spent, pending = self.totals()
            if pending or spent + pending + maximum > CAP:
                raise ValueError("Pilot budget exhausted or a reservation requires reconciliation")
            attempt = f"{packet}/{number + 1}"
            self.append({"event": "reserve", "attempt": attempt, "packet": packet, "stage": name,
                         "slot": slot, "route": model["tag"], "request_model": model["id"],
                         "ids": ids, "body_sha256": body_sha, "maximum": str(maximum)})
            start = monotonic()
            response = api("/chat/completions", key, body)
            cost = Decimal(str(response["usage"]["cost"]))
            if not cost.is_finite() or cost < 0:
                raise ValueError("OpenRouter returned an invalid cost; reconcile this attempt")
            billed = {"event": "response", "attempt": attempt, "packet": packet, "stage": name,
                      "slot": slot, "route": model["tag"], "response": response,
                      "cost": str(cost), "elapsed_seconds": round(monotonic() - start, 3),
                      "prompt_bytes": len(body)}
            try:
                billed["votes"] = validated_response(response, slot, ids)
            except (KeyError, TypeError, ValueError) as error:
                self.append(billed | {"fatal": str(error)})
                raise
            self.append(billed)
            if billed["votes"] is not None:
                return billed["votes"]
        raise ValueError(f"Vote validation failed after bounded retries for {name} / {slot}")


def packets(rows):
    size = PANEL["batch_size"]
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def model_requests(key, ledger, endpoints, name, criteria, groups):
    result = {}
    for slot, endpoint in endpoints.items():
        votes = {}
        for group in groups:
            votes.update(ledger.request(key, endpoint, slot, criteria, group, name))
        result[slot] = votes
    return result


def preflight(key, ledger, endpoints, development):
    rows, criteria = development["inputs"], development["criteria"]
    batch = model_requests(key, ledger, endpoints, "development", criteria, packets(rows))
    singles = model_requests(key, ledger, endpoints, "development_singles", criteria,
                             [[row] for row in rows[:8]])
    repeat = model_requests(key, ledger, endpoints, "development_repeat", criteria, packets(rows[:8]))
    return {slot: {"records_batched": len(batch[slot]), "paired_checks": len(singles[slot]),
                   "single_disagreements": sum(vote != batch[slot][record]
                                               for record, vote in singles[slot].items()),
                   "repeat_disagreements": sum(vote != batch[slot][record]
                                               for record, vote in repeat[slot].items())}
            for slot in MODELS}


def single_preflight(key, ledger, endpoints, development):
    rows, criteria = development["inputs"], development["criteria"]
    singles = model_requests(key, ledger, endpoints, "development_singles", criteria,
                             [[row] for row in rows])
    repeat = model_requests(key, ledger, endpoints, "development_singles_repeat", criteria,
                            [[row] for row in rows[:8]])
    return {slot: {"records_scored": len(singles[slot]), "repeated_records": len(repeat[slot]),
                   "repeat_disagreements": sum(vote != singles[slot][record]
                                               for record, vote in repeat[slot].items())}
            for slot in MODELS}


def review_plans(source_lock, target_lock, data, single=False):
    plans = {}
    for name, spec in source_lock["reviews"].items():
        plans[name] = (ARCHIVE / name, spec["hashes"])
    for name, spec in target_lock["reviews"].items():
        if name in plans:
            raise ValueError("Target must be distinct from every source")
        plans[name] = (data / name, spec["hashes"])
    result = {}
    count = 0
    for name, (folder, hashes) in plans.items():
        if directory_hashes(folder) != hashes:
            raise ValueError(f"Frozen input mismatch in {folder}")
        rows = read(folder / "inputs.json")
        instruction = (folder / "instruction.txt").read_text()
        criteria = instruction[instruction.index("Review:"):]
        if [row["id"] for row in rows] != read(folder / "design.json")["selected_ids"]:
            raise ValueError(f"Packet sequence and frozen design differ in {folder}")
        count += len(rows)
        result[name] = (criteria, [[row] for row in rows] if single else packets(rows))
    if count > PANEL["source_and_target_record_cap_per_model"]:
        raise ValueError("Frozen source and target sizes exceed the pilot record cap")
    return result


def forecast(ledger, endpoint_records, plans, single=False):
    total = Decimal(0)
    for slot, model in PANEL["models"].items():
        observed = [r for r in ledger.rows if r["event"] == "response" and not r.get("fatal")
                    and r["slot"] == slot and
                    r["stage"] == ("development_singles" if single else "development")]
        bytes_per_token = min(Decimal(r["prompt_bytes"]) / r["response"]["usage"]["prompt_tokens"]
                              for r in observed)
        for criteria, groups in plans.values():
            for group in groups:
                length = len(body_for(model, criteria, group))
                extra_tokens = int(Decimal(length) / bytes_per_token * Decimal("1.25")) + 1
                max_context = endpoint_records[slot]["context_length"]
                total += price(model, min(extra_tokens, max_context), MAX_OUTPUT)
    return total


def usage_summary(ledger):
    counts = Counter()
    cost = Decimal(0)
    for row in ledger.rows:
        if row["event"] == "response":
            counts["billed_responses"] += 1
            counts["validated_responses"] += bool(row.get("votes"))
            counts["prompt_tokens"] += row["response"]["usage"]["prompt_tokens"]
            usage = row["response"]["usage"]
            counts["completion_tokens"] += usage["completion_tokens"]
            counts["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens") or 0
            cost += Decimal(row["cost"])
    return dict(counts, cost_usd=str(cost))


def vote_files(out, name, votes):
    path = out / f"{name}-votes.json"
    if path.exists():
        if read(path) != votes:
            raise ValueError(f"Frozen vote file differs from validated ledger for {name}")
    else:
        write(path, votes)
    return votes


def run(key, action, out):
    source_lock = read(HERE / "source-lock.json")
    if source_lock != lock_source():
        raise ValueError("Source lock, study code, or panel settings changed")
    data = HERE / "data"
    target_lock = read(data / "targets-lock.json")
    development = read(data / "development.json")
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        single = action.endswith("-single")
        preflight_file = out / ("preflight-single.json" if single else "preflight.json")
        if action.startswith("finish") and not preflight_file.exists():
            raise ValueError("Complete and inspect the development preflight first")
        if (out / "results.json").exists():
            replay(out)
            return
        ledger = Ledger(out / "packets.jsonl")
        if ledger.totals()[1] or any(r.get("fatal") for r in ledger.rows):
            raise ValueError("Reconcile the outstanding reservation or fatal response before resuming")
        account = api("/key", key)["data"]
        limit, remaining = account.get("limit"), account.get("limit_remaining")
        if (limit is None or not 0 < Decimal(str(limit)) <= Decimal(PANEL["project_checkout_cap_usd"]) or account.get("limit_reset") is not None
                or remaining is None or Decimal(str(remaining)) <= 0 or account.get("is_free_tier")):
            raise ValueError("Use a funded inference key with a positive non-resetting limit of at most $20")
        endpoints = get_endpoints()
        development_check = single_preflight if single else preflight
        checks = development_check(key, ledger, endpoints, development)
        plans = review_plans(source_lock, target_lock, data, single=single)
        projection = forecast(ledger, endpoints, plans, single=single)
        summary = {"checks": checks, "forecast_usd": str(projection),
                   "usage_through_preflight": usage_summary(ledger),
                   "development_sha256": digest(data / "development.json"),
                   "targets_lock_sha256": digest(data / "targets-lock.json"),
                   "source_lock_sha256": digest(HERE / "source-lock.json"),
                   "runner_sha256": digest(Path(__file__)),
                   "endpoint_tags": {name: row["tag"] for name, row in endpoints.items()}}
        if action.startswith("preflight"):
            if not preflight_file.exists():
                write(preflight_file, summary)
            return
        frozen = read(preflight_file)
        fingerprints = ("checks", "development_sha256", "targets_lock_sha256", "source_lock_sha256",
                        "runner_sha256", "endpoint_tags")
        if any(summary[key] != frozen[key] for key in fingerprints):
            raise ValueError("Preflight, runner, or locked inputs changed")
        # Two or more changes among eight identical requests in any one model
        # warrant an explicit review of the frozen configuration.
        if single and any(result["repeat_disagreements"] >= 2 for result in checks.values()):
            raise ValueError("Single-record development repeats showed material instability")
        if projection + Decimal(frozen["usage_through_preflight"]["cost_usd"]) > CAP:
            raise ValueError("Projected pilot cost exceeds the budget")
        source_votes = {}
        for name in source_lock["reviews"]:
            source_votes[name] = vote_files(out, name, model_requests(key, ledger, endpoints, name,
                                                                     *plans[name]))
        issued = issue(source_lock, source_votes, MODELS, "hosted")
        issue_path = out / "issued.json"
        if issue_path.exists():
            if canonical(read(issue_path)) != canonical(json.loads(json.dumps(issued, default=float))):
                raise ValueError("Frozen source certificates disagree with replay")
        else:
            write(issue_path, issued)
        targets = {}
        for name, spec in target_lock["reviews"].items():
            votes = vote_files(out, name, model_requests(key, ledger, endpoints, name, *plans[name]))
            targets[name] = load_review(data / name, votes, spec["hashes"])
        result = evaluate(issued, targets)
        result["usage"] = usage_summary(ledger)
        result["vote_sha256"] = {name: digest(out / f"{name}-votes.json") for name in plans}
        write(out / "results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("catalog", "reconcile", "preflight", "finish", "preflight-single", "finish-single", "replay"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "catalog":
        endpoints = get_endpoints()
        write(args.path, {slot: {"tag": row["tag"], "status": row["status"],
                                 "pricing_usd_per_token": {key: str(value) for key, value in row["pricing"].items()},
                                 "context_length": row["context_length"],
                                 "max_completion_tokens": row["max_completion_tokens"]}
                          for slot, row in endpoints.items()})
    elif args.action == "replay":
        replay(args.path)
    else:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            parser.exit(2, "OPENROUTER_API_KEY is unavailable. No request was sent.\n")
        if args.action == "reconcile":
            with (args.path / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                usage = Decimal(str(api("/key", key)["data"]["usage"]))
                Ledger(args.path / "packets.jsonl").reconcile_one_uncharged_attempt(usage)
        else:
            run(key, args.action, args.path)


def replay(out):
    source = read(HERE / "source-lock.json")
    data = HERE / "data"
    target = read(data / "targets-lock.json")
    archived = read(out / "results.json")
    votes = {}
    for name, fingerprint in archived["vote_sha256"].items():
        path = out / f"{name}-votes.json"
        if digest(path) != fingerprint:
            raise ValueError(f"Frozen vote file mismatch for {name}")
        votes[name] = read(path)
    issued = issue(source, {name: votes[name] for name in source["reviews"]}, MODELS, "hosted")
    stored = read(out / "issued.json")
    if canonical(stored) != canonical(json.loads(json.dumps(issued, default=float))):
        raise ValueError("Replayed source certificates differ from issued certificates")
    targets = {name: load_review(data / name, votes[name], spec["hashes"])
               for name, spec in target["reviews"].items()}
    rerun = evaluate(issued, targets) | {"usage": usage_summary(Ledger(out / "packets.jsonl")),
                                        "vote_sha256": archived["vote_sha256"]}
    if canonical(archived) != canonical(json.loads(json.dumps(rerun, default=float))):
        raise ValueError("Replayed hosted results differ from archived results")
    print("Hosted source and held-out results reproduced.")


if __name__ == "__main__":
    main()
