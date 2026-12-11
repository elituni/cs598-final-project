"""Resume the frozen hosted pilot with pacing and exact interruption reconciliation."""

from collections import Counter
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import socket
import time
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import hosted

HERE = Path(__file__).resolve().parent


class ReconciledRetryLedger(hosted.Ledger):
    """Allow up to two extra transport attempts after verified uncharged interruptions."""

    def request(self, key, endpoint, slot, criteria, records, name):
        if (name, slot) != ("clinical_llm", "C"):
            return super().request(key, endpoint, slot, criteria, records, name)
        ids = [record["id"] for record in records]
        attempts = {row["attempt"] for row in self.rows
                    if row["event"] == "reserve" and row["stage"] == name
                    and row["slot"] == slot and row["ids"] == ids}
        uncharged = sum(row["event"] == "reconciled" and row["attempt"] in attempts
                        and Decimal(row["cost"]) == 0 for row in self.rows)
        limit = hosted.PANEL["max_attempts_per_packet"] + min(uncharged, 2)
        with patch.dict(hosted.PANEL, {"max_attempts_per_packet": limit}):
            return super().request(key, endpoint, slot, criteria, records, name)


def reconcile(out, key):
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = hosted.Ledger(out / "packets.jsonl")
        spent, pending = ledger.totals()
        if not pending:
            return
        remote = Decimal(str(hosted.api("/key", key)["data"]["usage"]))
        for _ in range(10):
            if remote >= spent:
                break
            # The usage counter can lag receipts already saved to the ledger.
            time.sleep(25)
            remote = Decimal(str(hosted.api("/key", key)["data"]["usage"]))
        print("Ledger usage", spent, "dedicated key usage", remote, flush=True)
        ledger.reconcile_one_uncharged_attempt(remote)
        print("Reconciled uncharged interruption", flush=True)


def finish(out, key):
    original_api = hosted.api
    original_model_requests = hosted.model_requests
    next_request = 0
    pacing = {"meta-llama/llama-3.3-70b-instruct": 8.4}
    target_labels = hosted.read(HERE / "data" / "clinical_llm" / "reference.json")
    primary_ids = {row["id"] for row in target_labels if row["label"] == "Keep"}

    def paced_api(path, auth=None, body=None):
        nonlocal next_request
        if path == "/chat/completions":
            model = json.loads(body)["model"]
            time.sleep(max(0, next_request - time.monotonic()))
            next_request = time.monotonic() + pacing.get(model, 0.8)
        return original_api(path, auth, body)

    def route_requests(key, ledger, endpoints, name, criteria, groups):
        if name != "clinical_llm":
            return original_model_requests(key, ledger, endpoints, name, criteria, groups)
        # Score available routes first, then finish the census for the primary endpoints.
        # Labels determine local scheduling only. The original requests are unchanged.
        available = {slot: endpoints[slot] for slot in "ABD"}
        votes = original_model_requests(key, ledger, available, name, criteria, groups)
        uncharged = {row["attempt"] for row in ledger.rows if row["event"] == "reconciled"}
        interruption_counts = Counter(row["ids"][0] for row in ledger.rows
                                      if row["event"] == "reserve" and row["stage"] == name
                                      and row["slot"] == "C" and row["attempt"] in uncharged)
        primary_first = sorted(groups, key=lambda packet: (
            packet[0]["id"] not in primary_ids, interruption_counts[packet[0]["id"]]))
        return votes | original_model_requests(key, ledger, {"C": endpoints["C"]}, name, criteria, primary_first)

    for _ in range(10):
        reconcile(out, key)
        try:
            with (patch.object(hosted, "api", paced_api),
                  patch.object(hosted, "model_requests", route_requests),
                  patch.object(hosted, "Ledger", ReconciledRetryLedger)):
                hosted.run(key, "finish-single", out)
            print("Completed frozen hosted pilot", flush=True)
            return
        except HTTPError as error:
            if error.code != 429:
                raise
            try:
                details = json.loads(error.read(65536)).get("error", {}).get("metadata", {}) or {}
            except (AttributeError, ValueError):
                details = {}
            limit_source = details.get("limit_source") if isinstance(details, dict) else None
            if limit_source not in ("openrouter_free_tier_per_minute", "upstream_provider_shared_pool"):
                limit_source = "unspecified"
            retry_after = error.headers.get("Retry-After", "")
            delay = max(int(retry_after), 90) if retry_after.isdecimal() else 90
            current = hosted.Ledger(out / "packets.jsonl").rows[-1]
            if delay > 300 or current["event"] != "reserve":
                raise
            request_model = current["request_model"]
            pacing[request_model] = min(10, 2 * pacing.get(request_model, 0.8))
            print("Rate limit for", current["slot"], limit_source, "sleeping", delay,
                  "seconds, new spacing", pacing[request_model], flush=True)
            time.sleep(delay)
        except URLError as error:
            if not isinstance(error.reason, socket.gaierror) or error.reason.errno != socket.EAI_AGAIN:
                raise
            print("Temporary DNS resolution failure. Waiting before verifying account usage.", flush=True)
            time.sleep(45)
    raise RuntimeError("Too many temporary rate limits to continue automatically")


def main():
    key = os.environ.get("OPENROUTER_API_KEY") or (HERE / "OPENROUTER_API_KEY").read_text().strip()
    finish(HERE / "hosted-output", key)


if __name__ == "__main__":
    main()
