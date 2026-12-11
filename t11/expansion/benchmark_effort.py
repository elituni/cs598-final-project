"""Time one archived certifier workload and document the active staff estimate."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from confirmatory import HERE, read
from analyze_confirmatory import frame_votes
from pilot_allocation import allocations
from study import config, write
import certify


STAFF_STEPS = {
    "Confirm archive labels, criteria, and frozen versions": [5, 10],
    "Set paths and parameters and launch": [3, 5],
    "Check joins, counts, and generated files": [2, 5],
    "Interpret and record the certificate and decision": [5, 10],
}


def benchmark(run, repeats):
    manifest = read(run / "frames.json")
    selection = read(run / "selection.json")
    first = read(run / "reviewer1.json")
    second = read(run / "target-reviewer2.json")
    # Choose the lower median audit budget before looking at any dependence findings.
    cases = sorted((min(60, sum(r["label"] == "Keep" for r in manifest["frames"][name]["inputs"]) // 2),
                    name) for name in selection["target_families"])
    budget, name = cases[(len(cases) - 1) // 2]
    labels, r1, r2, _ = frame_votes(manifest, name, first, second, selection["policies"][name])
    labels = {key: value for key, value in labels.items() if value == "Keep"}
    groups = tuple(sorted(key for key in labels if r1[key] == vote) for vote in "DK")
    rng = Random(20261211)
    sample = [key for group, quota in zip(groups, allocations(tuple(map(len, groups)), budget))
              for key in rng.sample(group, quota)]
    paths = {
        "reference": [{"id": key, "label": label} for key, label in labels.items()],
        "first": [{"id": key, "verdict": r1[key]} for key in labels],
        "second": [{"id": key, "verdict": r2[key]} for key in sample],
        "design": {"kind": "reviewer1_stratified", "selected_ids": sample,
                   "population": {"Keep": len(labels), "Drop": 0}},
        "config": config("B", "D", "Archived Advance audit timing"),
    }
    timings = []
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        command = [sys.executable, "-B", str(Path(certify.__file__).resolve())]
        for label, data in paths.items():
            path = folder / f"{label}.json"
            write(path, data)
            command.extend(["--" + label, str(path)])
        for index in range(repeats):
            output = folder / f"certificate-{index}.json"
            start = perf_counter()
            subprocess.run([*command, "--output", str(output)], check=True)
            timings.append(round(perf_counter() - start, 6))
            if index and output.read_bytes() != (folder / "certificate-0.json").read_bytes():
                raise ValueError("Certifier timing replay changed its output")
    return {
        "case": {"family": name, "expert_advances": len(labels), "reviewer2_votes": budget},
        "automated_seconds": {"trials": timings, "median": median(timings), "maximum": max(timings)},
        "active_staff_minutes_by_step": STAFF_STEPS,
        "active_staff_minutes_total": [sum(values[i] for values in STAFF_STEPS.values()) for i in range(2)],
        "staff_estimate_scope": "One reviewer pair, one prepared archive, with original first-stage labels, "
                                "votes, and criteria available. Planning estimate, without observed staff timestamps.",
        "excluded": ["archive discovery and curation", "fresh labeling", "unattended inference and waiting",
                     "full-text screening or adjudication"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "confirmatory-run")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose at least one timing repeat")
    print(json.dumps(benchmark(args.run, args.repeats), indent=2))
