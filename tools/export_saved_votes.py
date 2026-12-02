"""Build the compact Task 10 data bundle from the original frozen run."""

import argparse
import json
from pathlib import Path

from certifier.comparisons import TOPICS, quote_features
from certifier.inputs import read_json, write_json


CASE_ID = "02578c6514d91289c384"
CASE_NOTE = ("Luna treated the mention of mild or moderate COVID-19 as evidence that "
             "the patients were outside the eligible hospital setting.")


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def indexed(rows):
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Expected unique report IDs")
    return by_id


def export_review(run, output, topic):
    source = run / topic
    target = output / "reviews" / topic
    target.mkdir(parents=True, exist_ok=True)
    raw_input = indexed(read_json(source / "inputs.json"))
    reference = indexed(read_json(source / "reference.json"))
    qwen = indexed(json_lines(source / "qwen.jsonl"))
    luna = indexed([row for packet in sorted(source.glob("luna-[0-9][0-9].jsonl"))
                    for row in json_lines(packet)])
    design = read_json(source / "design.json")
    if not (raw_input.keys() == reference.keys() == qwen.keys() == luna.keys()
            == set(design["selected_ids"])):
        raise ValueError(f"Misaligned archive rows in {topic}")

    with (target / "votes.jsonl").open("x", encoding="utf-8") as stream:
        # Preserve reference order for the seeded sampling replay.
        for key, expert in reference.items():
            row = {
                "id": key, "label": expert["label"],
                "qwen": qwen[key]["verdict"], "luna": luna[key]["verdict"],
                "qwen_drop_probability": qwen[key]["label_probabilities"]["D"],
                "luna_confidence": luna[key]["confidence"],
                **quote_features(raw_input[key], luna[key]),
            }
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    for name in ("design.json", "scope.json"):
        write_json(target / name, read_json(source / name))
    cert_name = "source-certificate.json" if topic == "lpvr" else f"{topic}-certificate.json"
    write_json(target / "recorded-effort.json", read_json(run / cert_name)["effort"])

    if topic == "lpvr":
        if reference[CASE_ID]["label"] != "Keep" or qwen[CASE_ID]["verdict"] != "D" or luna[CASE_ID]["verdict"] != "D":
            raise ValueError("Expected the original shared-miss example")
        write_json(output / "example.json", {
            "review": topic, "id": CASE_ID, "title": raw_input[CASE_ID]["title"], "luna_reason_summary": CASE_NOTE,
        })


def export_wilson(wilson_path, development_path, output):
    wilson = read_json(wilson_path)
    keys = ("frame", "paired_cells", "conditional_minus_marginal", "luna_calibration",
            "t8_cutoff", "qwen_drop_threshold", "policies")
    summary = {key: wilson[key] for key in keys}
    summary["records"] = [{"id": row["id"], "label": row["label"],
                           "policies": {key: row["policies"][key] for key in ("r1", "r2")}}
                          for row in wilson["records"]]
    write_json(output / "wilson.json", summary)
    development = read_json(development_path)
    comparison = {key: development[key] for key in ("scope", "threshold")}
    for model in ("qwen9b", "qwen27b"):
        comparison[model] = {"policies": {"r1_native": development[model]["policies"]["r1_native"]}}
    write_json(output / "wilson-development.json", comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "wilson", "development", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("protocol.json", "inventory.json"):
        write_json(args.output / name, read_json(args.run / name))
    for topic in TOPICS:
        export_review(args.run, args.output, topic)
    export_wilson(args.wilson, args.development, args.output)


if __name__ == "__main__":
    main()
