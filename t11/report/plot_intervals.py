"""Plot the frozen source shared-miss intervals against the two target censuses."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


def main():
    report = Path(__file__).resolve().parent
    archive = report.parent / "hosted-output"
    issued = json.loads((archive / "issued.json").read_text())["pairs"]
    target = json.loads((archive / "results.json").read_text())["targets"]
    pairs = sorted(issued)
    card_color = "#167b78"
    llm_color = "#a64a20"
    source_color = "#303b55"
    cap_color = "#8b8d94"

    def shared(cert):
        return cert["metrics"]["both_drop"]["false_exclusion"]

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.65), sharex=True, sharey=True)
    for ax, (arm, title) in zip(axes, (("single", "One source review"),
                                      ("matched_multi", "Four source reviews"))):
        ax.axvline(.05, color=cap_color, linewidth=.9, linestyle="--", zorder=1)
        for y, pair in enumerate(pairs):
            src = shared(issued[pair][arm])
            low, high = src["interval"]
            ax.hlines(y, low, high, color=source_color, linewidth=2.2, zorder=2)
            ax.plot(src["estimate"], y, "o", color=source_color, markersize=3.4, zorder=3)
            ax.plot(shared(target["cardiac"][pair])["estimate"], y - .20, "^",
                    color=card_color, markersize=4.8, zorder=4)
            ax.plot(shared(target["clinical_llm"][pair])["estimate"], y + .20,
                    "D", color=llm_color, markersize=3.9, zorder=4)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_yticks(range(len(pairs)), pairs)
        ax.set_xticks([0, .2, .4, .6, .8])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(xlim=(-.015, .82), ylim=(len(pairs) - .55, -.5))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e4e7ed", linewidth=.8, zorder=0)

    fig.legend(handles=[
        Line2D([], [], color=source_color, lw=2.2, marker="o", markersize=3.4,
               label="Source estimate and 95% interval"),
        Line2D([], [], linestyle="none", color=card_color, marker="^", label="Cardiac surgery"),
        Line2D([], [], linestyle="none", color=llm_color, marker="D", label="Clinical LLMs"),
        Line2D([], [], color=cap_color, linestyle="--", label="5% cap"),
    ], ncols=4, loc="lower center", frameon=False, bbox_to_anchor=(.5, .015),
       handlelength=1.8, columnspacing=1.3)
    fig.subplots_adjust(left=.064, right=.985, bottom=.19, top=.89, wspace=.13)
    fig.savefig(report / "hosted-shared-miss.pdf", metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main()
