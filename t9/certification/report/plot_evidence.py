"""Plot the observed archive gaps and matched-budget precision comparison."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = ("source-certificate.json", "ivm-certificate.json", "raynauds-certificate.json",
             "ssri-certificate.json")
    names = ("Lopinavir–ritonavir", "Ivermectin", "Raynaud acupuncture", "SSRI")
    certificates = [json.loads((args.run / path).read_text()) for path in paths]
    gaps = [entry["independence_on_advances"]["estimate"] for entry in certificates]
    tolerance = 100 * certificates[0]["independence_tolerance"]
    revision = json.loads((args.run / "ivm-iteration-sensitivity.json").read_text())["designs"]
    widths = [revision[key]["mean_gap_interval_width_when_defined"]
              for key in ("paired_srs", "reviewer1_stratified")]

    figure, (audit, replay) = plt.subplots(1, 2, figsize=(7.0, 2.27), layout="constrained")
    color = "#155d65"
    audit.axvspan(-tolerance, tolerance, color="#dbeeed")
    audit.axvline(0, color="#67838e", linewidth=.7)
    values = [100 * value for value in gaps if value is not None]
    low, high = min([-tolerance, *values]) - 8, max([tolerance, *values]) + 12
    audit.set_xlim(low, high)
    for y, value in enumerate(gaps):
        if value is None:
            audit.text(.55, y, "Undefined", transform=audit.get_yaxis_transform(), va="center", fontsize=8)
        else:
            audit.plot(100 * value, y, "o", color=color, markersize=4)
    audit.set_yticks(range(len(names)), names)
    audit.set_ylim(len(names) - .5, -.5)
    audit.set_xlabel("Conditional miss-rate gap (pp)", fontsize=8)

    for y, width in enumerate(widths):
        if width is None:
            replay.text(.45, y, "Undefined", transform=replay.get_yaxis_transform(), va="center", fontsize=8)
        else:
            replay.barh(y, 100 * width, height=.43, color=color)
            replay.text(100 * width + 3, y, f"{100 * width:.1f}", va="center", fontsize=8)
    replay.set_yticks(range(2), ("Uniform", "Miss-focused"))
    replay.set_xlim(0, max([100 * w for w in widths if w is not None] + [0]) + 30)
    replay.invert_yaxis()
    replay.set_xlabel("Mean interval width (pp)", fontsize=8)
    for axis, title in ((audit, "A. Recorded archive gaps"), (replay, "B. Ivermectin sensitivity replay")):
        axis.set_title(title, loc="left", fontsize=9, fontweight="bold")
        axis.tick_params(labelsize=8)
        axis.spines[["right", "top"]].set_visible(False)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
