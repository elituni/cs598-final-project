"""Exploratory comparability replay on the 36 already evaluated review families."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
import json
from math import comb, log, sqrt
from pathlib import Path
import re


RUN = Path(__file__).resolve().parent / "fresh-run"
PAIR = "LH"
ARM = "admission_lead"
ADMISSION_OUTCOMES = ("correct_admit", "false_admit", "target_unresolved")
STOP_WORDS = frozenset("""
all and any are been but can could did does each for from had has have how into its may more
most not of on one only or other our out over such than that the their them then there these
they this those through under upon was were what when where which while who will with would
""".split())


def read(name):
    return json.loads((RUN / f"{name}.json").read_text())


def terms(text):
    return Counter(term for term in re.findall(r"[a-z]{3,}", text.casefold()) if term not in STOP_WORDS)


def rank_families(frames, source, targets):
    documents = {family: terms(frames[family]["criteria"]) for family in [source, *targets]}
    frequency = Counter(word for counts in documents.values() for word in counts)
    scores = {}
    for held_out in targets:
        # Fit document frequencies on the source and the other 35 families.
        # The held-out family's expert labels and model votes are never used here.
        held_out_words = documents[held_out]
        idf = {word: 1 + log((len(targets) + 1) / (count + 1 - (word in held_out_words)))
               for word, count in frequency.items() if count > (word in held_out_words)}
        vectors = [{term: (1 + log(count)) * idf[term] for term, count in documents[family].items()
                    if term in idf} for family in (source, held_out)]
        anchor, target = vectors
        norm = sqrt(sum(value**2 for value in anchor.values()) * sum(value**2 for value in target.values()))
        dot_product = sum(value * target[word] for word, value in anchor.items() if word in target)
        scores[held_out] = dot_product / norm if norm else 0.0
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def random_counts(total, positives, draws):
    """Exact number of selected positive families under uniform selection."""
    denominator = comb(total, draws)
    return {x: Fraction(comb(positives, x) * comb(total - positives, draws - x), denominator)
            for x in range(max(0, draws - total + positives), min(positives, draws) + 1)}


def quantile(distribution, q):
    cumulative = Fraction(0)
    for count, mass in distribution.items():
        cumulative += mass
        if cumulative >= q:
            return count
    raise ValueError("Random sampling probabilities must sum to one")


def curve(ranking, outcomes):
    total = len(ranking)
    full = Counter(outcomes.values())
    ordered = []
    counts = Counter()
    for _, tied in groupby(ranking, key=lambda item: item[1]):
        block = Counter(outcomes[family] for family, _ in tied)
        block_size = sum(block.values())
        n_above = sum(counts.values())
        for taken in range(1, block_size + 1):
            k = n_above + taken
            cutoff = taken == block_size
            observed = {key: counts[key] + (block[key] if cutoff else taken * block[key] / block_size)
                        for key in ADMISSION_OUTCOMES}
            expected = {key: k * full[key] / total for key in ADMISSION_OUTCOMES}
            limits = {}
            for key in ("correct_admit", "false_admit"):
                distribution = random_counts(total, full[key], k)
                limits[key] = [quantile(distribution, tail) for tail in (Fraction(1, 40), Fraction(39, 40))]
            ordered.append({"transferred": k, "score_cutoff": cutoff, "outcomes": observed,
                            "random_expected": expected, "random_middle_95_percent": limits})
        counts.update(block)
    return ordered


def analyze():
    verified = read("verified")
    result_sha256 = sha256((RUN / "results.json").read_bytes()).hexdigest()
    if result_sha256 != verified["result_sha256"]:
        raise ValueError("Study results did not match the verified digest")
    design = read("frames")
    source = design["candidate_source"]
    targets = design["target_bank"]
    frames = design["frames"]
    ranking = rank_families(frames, source, targets)
    rows = read("results")["comparisons"]
    results = {}
    for pair in (PAIR, "JH", "BQ", "LQ"):
        selected = [r for r in rows if r["arm"] == ARM and r["pair"] == pair]
        outcomes = {r["family"]: r["outcome"] for r in selected}
        if (len(selected) != len(outcomes) or set(outcomes) != set(targets)
                or any(r["source_action"] != "admit" for r in selected)
                or set(outcomes.values()) - set(ADMISSION_OUTCOMES)):
            raise ValueError(f"Expected one result per family for the frozen source admission of {pair}")
        results[pair] = curve(ranking, outcomes)
    primary_curve = results[PAIR]
    full = primary_curve[-1]["outcomes"]
    half = primary_curve[len(targets)//2 - 1]
    successes = full["correct_admit"]
    if not half["score_cutoff"]:
        raise ValueError("The fixed half-coverage checkpoint falls inside a score tie")
    random_tail = sum((mass for n, mass in random_counts(len(targets), successes, half["transferred"]).items()
                       if n >= half["outcomes"]["correct_admit"]), Fraction(0))
    same_domain = [family for family in targets if frames[family]["domain"] == frames[source]["domain"]]
    domain_outcomes = Counter(r["outcome"] for r in rows if r["arm"] == ARM and r["pair"] == PAIR
                              and r["family"] in same_domain)
    return {
        "status": "Exploratory reuse of the original 30 randomly drawn and six follow-up families",
        "source_arm": ARM, "source_family": source, "designated_pair": PAIR,
        "predictor": "Cosine of sublinear TF-IDF on archived eligibility criteria, with each target left out of IDF fitting. No outcome-based tuning.",
        "matched_coverage_checkpoint": "The top half of target families",
        "tie_handling": "At partial coverage within any tied score, outcomes are expected counts under random tie-breaking.",
        "majority_checkpoint": "First complete score cutoff retaining strictly more than half of confirmed admissions",
        "unresolved": "Shown separately and included as potential violations in the upper risk curve",
        "results_sha256": result_sha256, "ranking": ranking, "curves": results,
        "half_coverage": half, "half_random_admission_retention_tail": str(random_tail),
        "first_majority": next(r for r in primary_curve if r["score_cutoff"] and
                               2 * r["outcomes"]["correct_admit"] > successes),
        "same_domain": {"families": same_domain, "outcomes": dict(domain_outcomes)},
    }


def plot(result, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    points = result["curves"][result["designated_pair"]]
    full = points[-1]["outcomes"]
    n, positives = len(points), full["correct_admit"]
    x = [r["transferred"] / n for r in points]
    ink, muted, rule, random = "#142a3b", "#486073", "#08796f", "#68798a"
    orange, band = "#b6502c", "#e5ebf0"
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, (risk, retain) = plt.subplots(1, 2, figsize=(13, 6.75), facecolor="white")
    fig.subplots_adjust(left=.08, right=.96, top=.70, bottom=.252, wspace=.24)
    fig.text(.072, .93, "Does criteria similarity predict safe transfer?", color=ink, weight="bold", fontsize=23)
    fig.text(.072, .872, "Viguie 2020 admission for Haiku 4.5 → Mistral Nemo on 36 previously evaluated review families",
             color=muted, fontsize=11.0)
    fig.legend([Line2D([0], [0], color=rule, linewidth=2.6), Line2D([0], [0], color=random, linestyle="--"),
                Patch(facecolor=band), Line2D([0], [0], color=orange, linewidth=1.4, linestyle=":")],
               ["Criteria similarity", "Random selection (expected)", "Random selection (middle 95%)",
                "If unresolved cases also fail"],
               loc="upper left", bbox_to_anchor=(.066, .842), labelcolor=ink, frameon=False,
               fontsize=9.5, ncol=4, columnspacing=1.5)

    def panel(axis, key, denominator):
        actual = [r["outcomes"][key] / denominator(r) for r in points]
        expected = [r["random_expected"][key] / denominator(r) for r in points]
        low = [r["random_middle_95_percent"][key][0] / denominator(r) for r in points]
        high = [r["random_middle_95_percent"][key][1] / denominator(r) for r in points]
        axis.fill_between(x, low, high, color=band, zorder=1)
        axis.plot(x, expected, color=random, lw=1.5, linestyle="--", zorder=2)
        axis.plot(x, actual, color=rule, lw=2.6, zorder=4)
        axis.axvline(.5, color="#acbac6", lw=1.15, linestyle=(0, (3, 4)), zorder=1)
        axis.scatter(.5, actual[n//2-1], color=rule, ec="white", linewidths=.8, s=60, zorder=5)
        return actual

    actual_risk = panel(risk, "false_admit", lambda r: r["transferred"])
    worst_risk = [(r["outcomes"]["false_admit"] + r["outcomes"]["target_unresolved"]) / r["transferred"]
                  for r in points]
    risk.plot(x, worst_risk, color=orange, linestyle=":", lw=1.4, zorder=4)
    panel(retain, "correct_admit", lambda _: positives)
    risk.set_title("False admissions among allowed transfers", loc="left", color=ink, fontsize=11.7, weight="bold")
    retain.set_title("Confirmed admissions retained", loc="left", color=ink, fontsize=11.7, weight="bold")
    for axis in (risk, retain):
        axis.set(xlim=(0, 1.02), ylim=(0, 1.045), xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlabel("Share of families allowed to transfer", color=muted, fontsize=10.5, labelpad=9)
        axis.grid(color="#e0e8ee", alpha=.85, lw=.8)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6, colors=muted, labelsize=9.5)
    final_untied = max(r["transferred"] for r in points[:-1] if r["score_cutoff"])
    last_before_tie = points[final_untied - 1]["outcomes"]
    if final_untied < n - 1:
        for ax in (risk, retain):
            ax.axvline(final_untied/n, color="#acbac6", lw=1.15, linestyle=(0, (3, 4)), zorder=1)
        retain.scatter(final_untied/n, last_before_tie["correct_admit"]/positives,
                       color=ink, marker="D", s=34, zorder=5)
        risk.scatter(final_untied/n, actual_risk[final_untied-1], color=ink, marker="D", s=34, zorder=5)
    counts = result["half_coverage"]["outcomes"]
    fig.text(.072, .126, f"At 50% coverage the rule retained {counts['correct_admit']} of {positives} confirmed admissions, with "
             f"{counts['false_admit']} false and {counts['target_unresolved']} unresolved admissions among 18 transfers.",
             color=ink, fontsize=10.5, weight="bold")
    fig.text(.072, .088, f"Diamond marks the last cutoff before the bottom {n-final_untied} families tie. "
             "Beyond it, the rule line averages random tie-breaks.", color=muted, fontsize=9.3)
    fig.text(.072, .052, "The gray bands are pointwise random-selection ranges. Expert labels determine outcomes after ranking.",
             color=muted, fontsize=9.3)
    fig.savefig(destination, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--chart", type=Path)
    args = parser.parse_args()
    result = analyze()
    args.results.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.chart:
        plot(result, args.chart)


if __name__ == "__main__":
    main()
