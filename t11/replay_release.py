"""Reproduce the Task 11 report offline using the reduced GitHub archive."""

from collections import Counter
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
PRIMARY = Path("t11/expansion/confirmatory-run")
TRANSFER = Path("t11/transfer/fresh-run")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def same(expected, observed):
    if expected != observed:
        raise ValueError("Recomputed results differ from the frozen study")


def verify_transfer_receipts(run):
    """Check released vote decisions, costs, token sums and source timing."""
    pending = {}
    packets = Counter()
    costs = Counter()
    tokens = {}
    seen = {}
    plan = read(run / "protocol.json")
    locked = read(run / "verified.json")
    timing = read(run / "issuance-timing.json")
    same(timing["issued_sha256"], digest(run / "issued.json"))
    targets = set(read(run / "frames.json")["target_bank"])
    saved = {(phase, slot): read(run / f"{phase}-{slot}.json")
             for phase in ("source", "target") for slot in plan["models"]}
    with gzip.open(run / "packets.jsonl.gz", "rt") as stream:
        for line in stream:
            receipt = json.loads(line)
            attempt, kind = receipt["attempt"], receipt["event"]
            if kind == "reserve":
                pending[attempt] = receipt
                if (receipt["family"] in targets and
                        receipt["local_event_unix_ns"] <= timing["local_issued_unix_ns"]):
                    raise ValueError("A target reservation preceded source issuance")
                continue
            reservation = pending.pop(attempt)
            if kind != "response":
                same(Decimal(0), Decimal(receipt["cost"]))
                continue
            family, slot, record = (reservation[k] for k in ("family", "slot", "id"))
            phase = "target" if family in targets else "source"
            key = f"{phase}/{slot}"
            costs[key] += Decimal(receipt["cost"])
            packets[key] += 1
            usage = tokens.setdefault(key, Counter())
            for metric in ("prompt_tokens", "completion_tokens"):
                usage[metric] += receipt["response"]["usage"][metric]
            vote_key = (phase, slot, family, record)
            expected = saved[phase, slot][family][record]
            same(expected, receipt["votes"][record])
            if vote_key in seen:
                raise ValueError("Repeated scored vote")
            seen[vote_key] = expected
    same({}, pending)
    same(locked["packets"], dict(packets))
    same(locked["tokens"], tokens)
    same({key: Decimal(value) for key, value in locked["route_cost_usd"].items()}, costs)
    same(Decimal(locked["study_cost_usd"]), sum(costs.values()))
    same(sum(len(votes) for group in saved.values() for votes in group.values()), len(seen))
    same(locked["result_sha256"], digest(run / "results.json"))


def replay(work):
    def run(*args):
        subprocess.run([sys.executable, "-B", *map(str, args)], cwd=work, check=True)

    for directory in ("t11", "t9"):
        shutil.copytree(ROOT / directory, work / directory, ignore=shutil.ignore_patterns("__pycache__"))
    for compressed in (work / "t11").rglob("packets.jsonl.gz"):
        with gzip.open(compressed, "rb") as source, compressed.with_suffix("").open("wb") as dest:
            shutil.copyfileobj(source, dest)
    run("t11/hosted.py", "replay", "t11/hosted-output")
    frames = PRIMARY / "frames.json"
    for phase in ("issue", "analyze"):
        run("t11/expansion/analyze_confirmatory.py", phase, frames, PRIMARY)
    verify_transfer_receipts(work / TRANSFER)
    # The live runner lock records the original full-text input manifest.
    (work / TRANSFER / "run-lock.json").unlink()
    for script in ("evaluate.py", "audit_transfer.py"):
        for phase in ("issue", "analyze"):
            run(Path("t11/transfer") / script, phase, TRANSFER)
    for script, reference in (
        ("compare_reviews.py", "t11-comparability-analysis.json"),
        ("predict_review_outcomes.py", "t11-prediction-and-comparability.json"),
        ("narrow_prediction_intervals.py", "t11-narrower-intervals.json"),
    ):
        run(Path("t11/transfer") / script, reference)
        same(read(ROOT / "output" / reference), read(work / reference))
    run("t11/report/make_confirmatory.py", "manuscript-values")
    print("Verified source decisions, frozen results, transfer accounting and report values.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="task11-replay-") as directory:
        replay(Path(directory))
