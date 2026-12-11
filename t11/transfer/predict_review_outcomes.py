"""Explore comparability and backtest joint forecasts on the existing review bank."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
from random import Random
import re
from statistics import median, quantiles

from compare_reviews import ADMISSION_OUTCOMES, ARM, PAIR, RUN, curve, random_counts, rank_families, read


CELLS = ("DD", "DK", "KD", "KK")
ENDPOINTS = ("risk", "gap")
LEVELS = (80, 90, 95)
SEED = 110912
FIT = 16
FIT_METRICS = ("pooled", "criteria", "votes")
DESIGN_MENTIONS = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"randomi[sz]", r"controlled trial|comparat|comparator", r"cross.section|observational|cohort|case.control",
    r"systematic review|meta.analysis", r"qualitative|interview|ethnograph", r"scoping|evidence.gap map",
    r"simulat|projection|modeling|modelling", r"experiment|intervention", r"english.language|english only",
)]


def read_bank():
    locked = read("verified")
    for stem, expected in (("results", locked["result_sha256"]),
                           ("frames", read("protocol")["frames_sha256"]),
                           ("issued", read("issuance-timing")["issued_sha256"])):
        if sha256((RUN / f"{stem}.json").read_bytes()).hexdigest() != expected:
            raise ValueError(f"The archived {stem} file differs from the study lock")
    design = read("frames")
    targets = design["target_bank"]
    if len(targets) != 36 or len(set(targets)) != 36:
        raise ValueError("Expected the 36 distinct previously evaluated families")
    return design, read("results")["comparisons"]


def vote_profile(frame, first, second):
    strata = {label: Counter() for label in ("Keep", "Drop")}
    for row in frame["inputs"]:
        strata[row["label"]][first[row["id"]] + second[row["id"]]] += 1
    population = frame["population_counts"]
    return population, strata


def weighted_vote_mix(profile):
    """Estimate the population's unlabeled paired vote proportions using archive sampling weights."""
    population, strata = profile
    sample = {label: sum(counts.values()) for label, counts in strata.items()}
    total = sum(population.values())
    mix = tuple(sum(Fraction(population[label] * strata[label][cell], sample[label])
                    for label in population if population[label]) / total for cell in CELLS)
    if sum(mix) != 1:
        raise ValueError("Paired vote proportions must sum to one")
    return mix


def read_profiles(design, pair):
    source, targets, frames = (design[k] for k in ("candidate_source", "target_bank", "frames"))
    first, second = pair
    sf, ss = read(f"source-{first}"), read(f"source-{second}")
    tf, ts = read(f"target-{first}"), read(f"target-{second}")
    return {source: vote_profile(frames[source], sf[source], ss[source])} | {
        f: vote_profile(frames[f], tf[f], ts[f]) for f in targets}


def total_variation(a, b):
    return sum(abs(x-y) for x, y in zip(a, b)) / 2


def admission_rules(design, outcomes, mixes):
    source, targets, frames = (design[k] for k in ("candidate_source", "target_bank", "frames"))
    order = Random(SEED).sample(targets, len(targets))
    tie = {f: i for i, f in enumerate(order)}
    criteria = dict(rank_families(frames, source, targets))
    design_words = {f: {i for i, pattern in enumerate(DESIGN_MENTIONS) if pattern.search(frames[f]["criteria"])}
                    for f in [source, *targets]}
    vote_similarity = {f: 1 - float(total_variation(mixes[f], mixes[source])) for f in targets}

    def drop_rates(f):
        dd, dk, kd, _ = mixes[f]
        first_drop = dd + dk
        second_after_drop = dd / first_drop if first_drop else 0
        second_after_keep = kd / (1 - first_drop) if first_drop < 1 else 0
        return first_drop, second_after_drop, second_after_keep

    source_rates = drop_rates(source)
    rules = {
        "Eligibility wording": criteria,
        "Broad domain": {f: frames[f]["domain"] == frames[source]["domain"] for f in targets},
        "Study-design wording": {f: len(design_words[f] & design_words[source]) /
                                 max(1, len(design_words[f] | design_words[source])) for f in targets},
        "Paired vote distribution": vote_similarity,
        "Conditional vote rates": {f: -sum(abs(v - w) for v, w in zip(drop_rates(f), source_rates))
                                   for f in targets},
        "Low joint Drop rate": {f: -mixes[f][0] for f in targets},
    }
    ranks = {name: {f: sum(other < value for other in rule.values()) +
                    (sum(other == value for other in rule.values()) - 1) / 2
                    for f, value in rule.items()} for name, rule in rules.items()
             if name in ("Eligibility wording", "Paired vote distribution")}
    rules["Wording and paired votes"] = {f: sum(rank[f] for rank in ranks.values()) for f in targets}
    k = len(targets) // 2
    true_admits = sum(r["outcome"] == "correct_admit" for r in outcomes.values())
    random_dist = random_counts(len(targets), true_admits, k)
    report, masks = {}, set()
    bits = {f: 1 << i for i, f in enumerate(targets)}
    for name, values in rules.items():
        ranking = sorted(targets, key=lambda f: (-values[f], tie[f]))
        selected = ranking[:k]
        counts = Counter(outcomes[f]["outcome"] for f in selected)
        retained = counts["correct_admit"]
        report[name] = {
            "confirmed": retained, "false": counts["false_admit"], "unresolved": counts["target_unresolved"],
            "drop_exclusion": sum(outcomes[f]["target_expert_drop_exclusion"] for f in selected) / k,
            "selected": selected, "score_ties_at_cutoff": sum(values[f] == values[selected[-1]] for f in targets),
            "random_tail": float(sum(p for hits, p in random_dist.items() if hits >= retained)),
            "curve": curve([(f, values[f]) for f in ranking], {f: r["outcome"] for f, r in outcomes.items()}),
        }
        masks.add(sum(bits[f] for f in selected))

    best = max(r["confirmed"] for r in report.values())
    # The same hypothetical set of six genuine admissions is used for every rule.
    # This counts the chance that any rule does as well under uniform placement.
    qualifying = 0
    for assigned in combinations(bits.values(), true_admits):
        mask = sum(assigned)
        qualifying += any((mask & candidate).bit_count() >= best for candidate in masks)
    matched_expected = {key: sum(r["outcome"] == key for r in outcomes.values()) * k / len(targets)
                        for key in ADMISSION_OUTCOMES}
    return {"coverage": k / len(targets), "random_expected": matched_expected, "rules": report,
            "best_retention_family_permutation_tail": qualifying / comb(len(targets), true_admits),
            "majority_and_lower_risk": [name for name, result in report.items()
                                        if 2 * result["confirmed"] > true_admits
                                        and result["false"] + result["unresolved"] <
                                        matched_expected["false_admit"] + matched_expected["target_unresolved"]]}


def bootstrap_drop_sample(design, outcomes, profiles):
    """Sensitivity to the sampled expert Drops, keeping the Advance censuses fixed."""
    rng = Random(SEED + 100)
    source, targets = design["candidate_source"], design["target_bank"]
    repeats = 500
    tally = Counter()
    for _ in range(repeats):
        mixes = {}
        for f, (population, strata) in profiles.items():
            observed = strata["Drop"]
            n = sum(observed.values())
            drop = Counter(rng.choices(CELLS, weights=[observed[cell] for cell in CELLS], k=n))
            mixes[f] = weighted_vote_mix((population, strata | {"Drop": drop}))
        selected = sorted(targets, key=lambda f: (total_variation(mixes[f], mixes[source]), f))[:len(targets)//2]
        tally[sum(outcomes[f]["outcome"] == "correct_admit" for f in selected)] += 1
    return {"resamples": repeats, "retained_confirmed_counts": dict(tally)}


def evaluate_vote_rule(design, outcomes, mixes):
    """Apply the same vote-distance rule to another pair with a source admission."""
    source, targets = design["candidate_source"], design["target_bank"]
    k = len(targets) // 2
    tie = {f: i for i, f in enumerate(Random(SEED).sample(targets, len(targets)))}
    selected = sorted(targets, key=lambda f: (total_variation(mixes[f], mixes[source]), tie[f]))[:k]
    full = Counter(r["outcome"] for r in outcomes.values())
    counts = Counter(outcomes[f]["outcome"] for f in selected)
    if set(full) - set(ADMISSION_OUTCOMES):
        raise ValueError("The sensitivity comparison expects a source admission")
    return {"outcomes": {key: counts[key] for key in ADMISSION_OUTCOMES},
            "random_expected": {key: full[key] * k / len(targets) for key in ADMISSION_OUTCOMES}}


def text_dissimilarities(frames, families):
    from compare_reviews import terms

    vocab = {f: set(terms(frames[f]["criteria"])) for f in families}
    return {a: {b: 1 - len(vocab[a] & vocab[b]) / max(1, len(vocab[a] | vocab[b]))
                for b in families} for a in families}


def center(method, known, target, outcomes, distances, source_center):
    if method == "source":
        return source_center
    subset = known if method == "pooled" else sorted(known, key=lambda f: distances[method][target][f])[:6]
    point = {}
    for metric in ENDPOINTS:
        values = [outcomes[f][metric] for f in subset if outcomes[f][metric] is not None]
        point[metric] = median(values) if values else source_center[metric]
    return point


def residual(actual, predicted, scales):
    # The prediction set always contains the possibility of an undefined gap.
    return max(abs(actual[k] - predicted[k]) / scales[k] for k in ENDPOINTS if actual[k] is not None)


def signed_scales(fit, outcomes, medians):
    """Use lower and upper fitting-set tails to let the rectangle expand asymmetrically."""
    scales = {}
    for k in ENDPOINTS:
        tails = quantiles([outcomes[f][k] for f in fit if outcomes[f][k] is not None], n=10, method="inclusive")
        scales[k] = (max(.02, medians[k] - tails[0]), max(.02, tails[-1] - medians[k]))
    return scales


def joint_score(actual, predicted, scales):
    return max(max((predicted[k] - actual[k])/scales[k][0], (actual[k] - predicted[k])/scales[k][1])
               for k in ENDPOINTS if actual[k] is not None)


def forecast(outcomes, targets, order, distances, source_center):
    rows = []
    for target in targets:
        remaining = [f for f in order if f != target]
        fit, calibration = remaining[:FIT], remaining[FIT:]
        if len(calibration) != 19:
            raise ValueError("This backtest requires 19 calibration families per held-out target")
        medians = {k: median(outcomes[f][k] for f in fit if outcomes[f][k] is not None) for k in ENDPOINTS}
        scales = {k: max(.02, median(abs(outcomes[f][k] - medians[k]) for f in fit if outcomes[f][k] is not None))
                  for k in ENDPOINTS}
        # Select the adaptive rule using only the 16 fitting families. Calibration
        # families play no role in choosing the predictor or its endpoint scales.
        error = {method: median(residual(outcomes[f], center(method, [g for g in fit if g != f], f,
                                                             outcomes, distances, source_center), scales)
                                for f in fit) for method in FIT_METRICS}
        choice = min(FIT_METRICS, key=lambda method: error[method])
        symmetric = {k: (v, v) for k, v in scales.items()}
        for label, method, widths in (("historical center", "source", symmetric),
                                      ("pooled median", "pooled", symmetric),
                                      ("fit-selected predictor", choice, symmetric),
                                      ("asymmetric pooled", "pooled", signed_scales(fit, outcomes, medians))):
            scores = sorted(joint_score(outcomes[f], center(method, fit, f, outcomes, distances, source_center), widths)
                            for f in calibration)
            estimate = center(method, fit, target, outcomes, distances, source_center)
            observed = outcomes[target]
            for level in LEVELS:
                rank = (level * (len(scores) + 1) + 99) // 100
                q = scores[rank-1]
                interval = {k: [max(0. if k == "risk" else -1., estimate[k] - q * widths[k][0]),
                                min(1., estimate[k] + q * widths[k][1])] for k in ENDPOINTS}
                covered = {k: interval[k][0] - 1e-12 <= observed[k] <= interval[k][1] + 1e-12
                           if observed[k] is not None else None for k in ENDPOINTS}
                rows.append({"family": target, "predictor": label, "fit_method": method, "level": level,
                             "observed": {k: observed[k] for k in ENDPOINTS}, "interval": interval,
                             "covers": covered, "joint_defined": all(covered.values()) if covered["gap"] is not None else None,
                             "joint_including_undefined": covered["risk"] and covered["gap"] is not False})
    return rows


def prediction_summary(rows):
    summary = {}
    for predictor in dict.fromkeys(r["predictor"] for r in rows):
        summary[predictor] = {}
        for level in LEVELS:
            at_level = [r for r in rows if r["level"] == level and r["predictor"] == predictor]
            width = {k: sorted(r["interval"][k][1] - r["interval"][k][0] for r in at_level) for k in ENDPOINTS}
            summary[predictor][level] = {
                "n": len(at_level), "defined": sum(r["joint_defined"] is not None for r in at_level),
                "risk_covered": sum(r["covers"]["risk"] for r in at_level),
                "gap_covered": sum(r["covers"]["gap"] is True for r in at_level),
                "joint_defined_covered": sum(r["joint_defined"] is True for r in at_level),
                "joint_with_undefined_covered": sum(r["joint_including_undefined"] for r in at_level),
                "median_width": {k: median(v) for k, v in width.items()},
                "width_range": {k: [v[0], v[-1]] for k, v in width.items()},
                "fit_choices": dict(Counter(r["fit_method"] for r in at_level)),
            }
    return summary


def make_charts(result, directory):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.family"] = "DejaVu Sans"
    ink, muted, teal, rust, gray = "#162c3d", "#475d6f", "#08796f", "#b44938", "#dce5ec"
    colors = (teal, rust, gray)
    comp = result["comparability"]
    rules = [("Random selection (expected)", tuple(comp["random_expected"][k] for k in ADMISSION_OUTCOMES))]
    rules.extend((name, tuple(r[k] for k in ("confirmed", "false", "unresolved")))
                 for name, r in comp["rules"].items())
    fig, ax = plt.subplots(figsize=(11.8, 5.9), facecolor="white")
    fig.subplots_adjust(left=.29, right=.955, top=.735, bottom=.217)
    fig.text(.06, .925, "Which comparability rules kept genuine admissions?", weight="bold", fontsize=21, color=ink)
    fig.text(.06, .858, "Each rule allows 18 of 36 review families to inherit the Haiku → Nemo admission",
             fontsize=11, color=muted)
    fig.legend([Patch(facecolor=c) for c in colors], ["Confirmed", "False admission", "Unresolved"],
               loc="upper left", bbox_to_anchor=(.051, .830), frameon=False, ncol=3, labelcolor=ink, fontsize=10)
    for i, (_, counts) in enumerate(rules):
        left = 0
        for j, count in enumerate(counts):
            if count:
                ax.barh(i, count, left=left, height=.62, color=colors[j], zorder=2,
                        alpha=.66 if i == 0 else 1)
                ax.text(left+count/2, i, f"{count:g}", ha="center", va="center", weight="bold", fontsize=10.3,
                        color=ink if j == 2 else "white", zorder=3)
            left += count
    ax.set(yticks=range(len(rules)), yticklabels=[n for n, _ in rules], xticks=[0, 3, 6, 9, 12, 15, 18],
           xlim=(0, 18), ylim=(len(rules)-.5, -.5))
    ax.set_xlabel("Number of review families", fontsize=10.3, color=muted, labelpad=6)
    ax.grid(axis="x", color="#e9eef3", lw=.65, zorder=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=ink, labelsize=9.4, pad=6)
    fig.text(.06, .095, "The paired-vote rule estimates how often the models jointly vote Advance, jointly vote Drop, or disagree.",
             fontsize=9.4, color=muted)
    fig.text(.06, .054, "Vote proportions use archive sampling weights. Tied scores use a fixed random order.",
             fontsize=9.4, color=muted)
    fig.savefig(directory / "t11-comparability-rule-search.png", dpi=170, facecolor="white")
    plt.close(fig)

    names = {"B": "Gemma 3 27B", "D": "Mistral Small 3.2", "H": "Mistral Nemo", "J": "DeepSeek V4 Flash",
             "L": "Haiku 4.5", "P": "Mistral Nemo (strict)*", "Q": "DeepSeek V4 Flash (strict)"}
    pairs = ("BD", "LH", "HL", "BH", "JH", "BP", "BQ", "LP", "LQ")
    rows = [result["prediction_summaries"][pair]["fit-selected predictor"][95] for pair in pairs]
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 6.6), facecolor="white",
                             gridspec_kw={"width_ratios": [3.65, 2.65, 2.65, 1.05], "wspace": .15})
    fig.subplots_adjust(left=.053, right=.967, top=.73, bottom=.188)
    fig.text(.053, .925, "How wide were the 95% prediction intervals?", weight="bold", fontsize=24, color=ink)
    fig.text(.053, .868, "Leave-one-family-out replay on 36 reviews per pair · numerical predictions without admission thresholds",
             fontsize=11.5, color=muted)
    headers = ("Reviewer 1 → Reviewer 2", "Shared-miss interval width", "Dependence-gap interval width", "Joint hits /\ndefined gaps")
    for ax, header in zip(axes, headers):
        ax.set(yticks=[], ylim=(8.51, -.51))
        ax.spines[:].set_visible(False)
        ax.text(0, 1.035, header, va="bottom", color=ink, fontsize=11, weight="bold", transform=ax.transAxes)
        for row in range(8):
            ax.axhline(row+.5, color="#e8edf2", zorder=0, lw=.7)
    for ax in (axes[0], axes[3]):
        ax.set(xlim=(0, 1), xticks=[])
    for ax, metric, limit, tick in ((axes[1], "risk", 100, 25), (axes[2], "gap", 200, 50)):
        ax.set(xlim=(0, limit * 1.16), xticks=list(range(0, limit+1, tick)))
        ax.set_xlabel("Median width (percentage points)", labelpad=7, color=muted, fontsize=9.5)
        ax.grid(axis="x", color="#e8edf2", lw=.7, zorder=0)
        ax.tick_params(length=0, colors=muted, labelsize=9)
        for i, (pair, row) in enumerate(zip(pairs, rows)):
            value = 100 * row["median_width"][metric]
            color = teal if pair == "LH" else "#6d899b"
            ax.barh(i, value, color=color, height=.52, zorder=2)
            ax.text(value + .025 * limit, i, f"{value:.1f}", ha="left", va="center", fontsize=9.1, color=ink)
    for i, (pair, row) in enumerate(zip(pairs, rows)):
        first, second = pair
        axes[0].text(0, i, f"{names[first]} → {names[second]}", va="center", fontsize=9.8,
                     color=ink, weight="bold" if pair == "LH" else "normal")
        axes[3].text(0, i, f"{row['joint_defined_covered']}/{row['defined']}", va="center", fontsize=9.8, color=ink)
    fig.text(.053, .088, "One review is held out at a time. The remaining 35 supply 16 fitting and 19 calibration families.",
             fontsize=9.8, color=muted)
    fig.text(.053, .054, "Joint hits require both endpoints to be covered. Undefined gaps are omitted from this column. * Strict Nemo usually deferred to humans.",
             fontsize=9.8, color=muted)
    fig.savefig(directory / "t11-joint-prediction-intervals.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--charts", type=Path)
    args = parser.parse_args()
    design, comparisons = read_bank()
    targets = design["target_bank"]
    text_distances = text_dissimilarities(design["frames"], targets)
    certs = read("issued")["certificates"]
    primary_order = Random(SEED).sample(targets, len(targets))
    heldout, summaries, sensitivity, cross_pair = {}, {}, {}, {}
    for pair in certs:
        outcomes = {r["family"]: r for r in comparisons if r["pair"] == pair and r["arm"] == ARM}
        if set(outcomes) != set(targets):
            raise ValueError(f"Missing target outcomes for {pair}")
        profiles = read_profiles(design, pair)
        mixes = {f: weighted_vote_mix(profile) for f, profile in profiles.items()}
        vote_distances = {a: {b: total_variation(mixes[a], mixes[b]) for b in targets} for a in targets}
        distances = {"criteria": text_distances, "votes": vote_distances}
        source_cert = certs[pair][ARM]
        source_center = {"risk": source_cert["metrics"]["both_drop"]["false_exclusion"]["estimate"],
                         "gap": source_cert["independence_on_advances"]["estimate"]}
        heldout[pair] = forecast(outcomes, targets, primary_order, distances, source_center)
        summaries[pair] = prediction_summary(heldout[pair])
        if pair in ("JH", "BQ", "LQ"):
            cross_pair[pair] = evaluate_vote_rule(design, outcomes, mixes)
        if pair == PAIR:
            comparability = admission_rules(design, outcomes, mixes)
            comparability["sampled_drop_sensitivity"] = bootstrap_drop_sample(design, outcomes, profiles)
            for seed in range(SEED + 1, SEED + 11):
                order = Random(seed).sample(targets, len(targets))
                sensitivity[seed] = prediction_summary(forecast(outcomes, targets, order, distances, source_center))
    result = {"scope": "Exploratory replay on 36 previously evaluated families, all nine ordered pairs",
              "seed": SEED, "primary_order": primary_order, "proper_fit": FIT, "calibration": 19,
              "comparability": comparability, "vote_rule_other_admitted_pairs": cross_pair, "prediction_summaries": summaries,
              "designated_pair_split_sensitivity": sensitivity, "heldout_predictions": heldout}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.charts:
        make_charts(result, args.charts)


if __name__ == "__main__":
    main()
