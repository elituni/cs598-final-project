"""Compare locally adaptive forecasts and fixed-budget audits on archived review families."""

import argparse
from fractions import Fraction
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles
import sys

import numpy as np

from predict_review_outcomes import (
    ARM, CELLS, ENDPOINTS, FIT, PAIR, SEED, joint_score, read_bank, read_profiles,
    signed_scales, text_dissimilarities, total_variation, weighted_vote_mix,
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expansion"))
from finite_expectation import allocations, hypergeom_support, interval_count


MODELS = ("pooled", "vote_local", "criteria_vote_local", "vote_ridge", "vote_cell_transport")
FIT_SEEDS = tuple(range(SEED, SEED + 11))
AUDIT_BUDGETS = (20, 40, 60, 120)
HUMAN_BUDGETS = (300, 1200, 3600)
SCOUT_REPEATS = 256
NEIGHBORS = 8


def median_point(known, outcomes):
    return {k: median(outcomes[f][k] for f in known if outcomes[f][k] is not None) for k in ENDPOINTS}


def vote_vectors(design, profiles):
    mixes = {f: weighted_vote_mix(profile) for f, profile in profiles.items()}
    features = {f: np.sqrt([float(x) for x in mix]) for f, mix in mixes.items()}
    text = text_dissimilarities(design["frames"], design["target_bank"])
    vote = {a: {b: float(total_variation(mixes[a], mixes[b])) for b in text} for a in text}
    domain = {f: design["frames"][f]["domain"] for f in text}
    distances = {"vote_local": vote,
                 "criteria_vote_local": {a: {b: vote[a][b] + .35 * text[a][b] + .12 * (domain[a] != domain[b])
                                              for b in text} for a in text}}
    return mixes, features, distances


def ridge_prediction(known, target, outcomes, features):
    point = {}
    for k in ENDPOINTS:
        usable = [f for f in known if outcomes[f][k] is not None]
        inputs = np.stack([features[f] for f in usable])
        labels = np.array([outcomes[f][k] for f in usable])
        location = inputs.mean(axis=0)
        scale = np.maximum(.02, inputs.std(axis=0))
        normalized = (inputs - location) / scale
        base = labels.mean()
        coef = np.linalg.solve(normalized.T @ normalized + 8 * np.eye(inputs.shape[1]),
                               normalized.T @ (labels - base))
        point[k] = float(np.clip(base + ((features[target] - location) / scale) @ coef,
                                 0 if k == "risk" else -1, 1))
    return point


def cell_prediction(known, target, outcomes, mixes, profiles):
    advance = [mean(Fraction(profiles[f][1]["Keep"][cell], sum(profiles[f][0].values()))
                    for f in known) for cell in CELLS]
    volume = [mean(mixes[f][i] for f in known) for i in range(4)]
    weights = [float(mixes[target][i] * advance[i] / volume[i]) if volume[i] else 0. for i in range(4)]
    dd, dk, kd, kk = weights
    fallback = median_point(known, outcomes)
    return {"risk": dd / sum(weights) if sum(weights) else fallback["risk"],
            "gap": dd / (dd + dk) - kd / (kd + kk) if dd + dk and kd + kk else fallback["gap"]}


def forecasts(design, outcomes, profiles, order):
    targets = design["target_bank"]
    mixes, features, distances = vote_vectors(design, profiles)
    source = design["candidate_source"]
    top = set(sorted(targets, key=lambda f: (total_variation(mixes[f], mixes[source]), f))[:18])
    rows = []
    for held in targets:
        rest = [f for f in order if f != held]
        fit, cal = rest[:FIT], rest[FIT:]
        if len(set(fit) | set(cal)) != 35 or held in fit or held in cal:
            raise ValueError("The proper fit and calibration samples must exclude the target family")
        pooled_point = median_point(fit, outcomes)
        pooled_scale = signed_scales(fit, outcomes, pooled_point)

        def local_prediction(method, family):
            neighbors = sorted(fit, key=lambda f: distances[method][family][f])[:NEIGHBORS]
            point = median_point(neighbors, outcomes)
            around = signed_scales(neighbors, outcomes, point)
            scale = {k: tuple(.65 * a + .35 * b for a, b in zip(around[k], pooled_scale[k])) for k in ENDPOINTS}
            return point, scale

        radius = mean(sorted(distances["vote_local"][held][f] for f in fit)[:4])
        fit_radii = [mean(sorted(distances["vote_local"][f][g] for g in fit if f != g)[:4]) for f in fit]
        supported = radius <= quantiles(fit_radii, n=4, method="inclusive")[-1]
        for model in MODELS:
            if model == "pooled":
                predict = lambda _: (pooled_point, pooled_scale)
            elif model in distances:
                predict = lambda family: local_prediction(model, family)
            else:
                if model == "vote_ridge":
                    point_fit = lambda known, family: ridge_prediction(known, family, outcomes, features)
                else:
                    point_fit = lambda known, family: cell_prediction(known, family, outcomes, mixes, profiles)
                errors = {f: {k: None if outcomes[f][k] is None else outcomes[f][k] - point[k] for k in ENDPOINTS}
                          for f in fit for point in [point_fit([g for g in fit if f != g], f)]}
                scale = signed_scales(fit, errors, dict.fromkeys(ENDPOINTS, 0.0))
                predict = lambda family: (point_fit(fit, family), scale)
            scores = sorted(joint_score(outcomes[f], *predict(f)) for f in cal)
            estimate, scale = predict(held)
            # 19 calibration families makes their maximum the nominal 95% cutoff.
            cutoff = scores[(95 * (len(cal)+1) + 99)//100 - 1]
            interval = {k: (max(0. if k == "risk" else -1., estimate[k] - cutoff * scale[k][0]),
                            min(1., estimate[k] + cutoff * scale[k][1])) for k in ENDPOINTS}
            observed = {k: outcomes[held][k] for k in ENDPOINTS}
            hit = {k: interval[k][0]-1e-12 <= observed[k] <= interval[k][1]+1e-12
                   if observed[k] is not None else None for k in ENDPOINTS}
            rows.append({"method": model, "family": held, "interval": interval, "observed": observed,
                         "joint": hit["risk"] and hit["gap"] is not False,
                         "joint_defined": all(hit.values()) if hit["gap"] is not None else None,
                         "source_vote_near": held in top, "in_vote_support": supported})
    return rows


def summarize(rows):
    return {"n": len(rows), "defined": sum(r["joint_defined"] is not None for r in rows),
            "joint_with_undefined": sum(r["joint"] for r in rows),
            "joint_defined": sum(r["joint_defined"] is True for r in rows),
            "median_width": {k: median(r["interval"][k][1] - r["interval"][k][0] for r in rows)
                             for k in ENDPOINTS} if rows else {k: None for k in ENDPOINTS}}


def target_allocation(sizes, budget, policy):
    if policy == "balanced":
        return allocations(sizes, budget)
    misses, keeps = sizes
    if policy == "misses first":
        audit_misses = min(misses, max(2 * budget // 3, budget - keeps))
        return audit_misses, budget - audit_misses
    if policy != "size-adaptive":
        raise ValueError(f"Unknown audit allocation: {policy}")

    def approximate_width(size, draws):
        if draws == size:
            return 0.0
        if not draws:
            return 1.0
        # This is only an allocation proxy. The final count bounds are exact.
        return min(1 - draws / size, 2.25 * sqrt((size - draws) / (draws * (size - 1))))

    candidates = [(a, budget-a) for a in range(max(0, budget-keeps), min(misses, budget)+1)]
    return min(candidates, key=lambda draws: sum(approximate_width(m, a) for m, a in zip(sizes, draws)))


def target_audit(profile, budget, policy="balanced"):
    population, groups = profile
    dd, dk, kd, kk = [groups["Keep"][cell] for cell in CELLS]
    n = dd + dk + kd + kk
    if n != population["Keep"]:
        raise ValueError("Expected expert Advance census for the target audit replay")
    sizes, shared = (dd + dk, kd + kk), (dd, kd)
    draws = target_allocation(sizes, min(budget, n), policy)
    uncertain = sum(a < m for a, m in zip(draws, sizes))
    alpha = .05 / (2 * max(1, uncertain))
    options = [[(*interval_count(x, m, a, alpha), probability)
                for x, probability in hypergeom_support(m, successes, a)]
               for m, successes, a in zip(sizes, shared, draws)]
    width_counts = [sum((h - l) * p for l, h, p in group) for group in options]
    risk_width = width_counts[0] / n
    gap_width = sum(w / m for w, m in zip(width_counts, sizes)) if min(sizes) else None
    # Joint coverage of the stratum counts is a lower bound on coverage of the
    # projected risk and gap. For defined gaps also enumerate the projection.
    count_cover = np.prod([sum(p for l, h, p in group if l <= s <= h) for group, s in zip(options, shared)])
    coverage = None
    if min(sizes):
        exact_gap = Fraction(dd, sizes[0]) - Fraction(kd, sizes[1])
        coverage = sum(pd * pa for dl, dh, pd in options[0] if dl <= dd <= dh
                       for al, ah, pa in options[1] if Fraction(dl, sizes[0]) - Fraction(ah, sizes[1]) <= exact_gap
                       <= Fraction(dh, sizes[0]) - Fraction(al, sizes[1]))
    return {"reviewer2_calls": sum(draws), "reviewer1_misses": sizes[0], "misses_censused": draws[0] == sizes[0],
            "expected_width": {"risk": risk_width, "gap": gap_width}, "joint_coverage": coverage,
            "stratum_count_coverage": float(count_cover), "advance_census": n}


def audit_summary(rows):
    defined = [r for r in rows.values() if r["joint_coverage"] is not None]
    partial = [r for r in defined if r["reviewer2_calls"] < r["advance_census"]]
    groups = {"censused_misses": [r for r in partial if r["misses_censused"]],
              "sampled_misses": [r for r in partial if not r["misses_censused"]]}
    return {"defined": len(defined), "censused_first_misses": sum(r["misses_censused"] for r in defined),
            "censused_all_advances": sum(r["reviewer2_calls"] == r["advance_census"] for r in defined),
            "median_calls": median(r["reviewer2_calls"] for r in defined),
            "median_expected_width": {k: median(r["expected_width"][k] for r in defined) for k in ENDPOINTS},
            "min_joint_coverage": min(r["joint_coverage"] for r in defined),
            "partial_audits": len(partial),
            "partial_gap_width": median(r["expected_width"]["gap"] for r in partial) if partial else None,
            "partial_audit_groups": {name: {"families": len(group),
                                             "median_expected_gap_width": median(r["expected_width"]["gap"] for r in group)
                                             if group else None} for name, group in groups.items()}}


def scout_count_intervals(observations, population, draws):
    """Invert the hypergeometric tails for a joint 95% region on four cell counts."""
    from scipy.stats import hypergeom

    observed, inverse = np.unique(observations, return_inverse=True)
    min_feasible = observed.copy()
    max_feasible = population - draws + observed
    tail = .05 / 8
    left, right = min_feasible.copy(), max_feasible.copy()
    while np.any(left < right):
        mid = (left + right) // 2
        accept = hypergeom.sf(observed - 1, population, mid, draws) >= tail
        update = left < right
        right = np.where(update & accept, mid, right)
        left = np.where(update & ~accept, mid + 1, left)
    lower = left[inverse].reshape(observations.shape)
    left, right = min_feasible.copy(), max_feasible.copy()
    while np.any(left < right):
        mid = (left + right + 1) // 2
        accept = hypergeom.cdf(observed, population, mid, draws) >= tail
        update = left < right
        left = np.where(update & accept, mid, left)
        right = np.where(update & ~accept, mid - 1, right)
    return lower, left[inverse].reshape(observations.shape)


def divide_top_bottom(top, bottom, default):
    denominator = top + bottom
    return np.divide(top, denominator, out=np.full_like(denominator, default, dtype=float), where=denominator > 0)


def unlabeled_target_scout(profile, budget, rng):
    population, strata = profile
    total = sum(population.values())
    advance = [strata["Keep"][k] for k in CELLS]
    dd, dk, kd, kk = advance
    if dd + dk == 0 or kd + kk == 0:
        return None  # Numerical gap has no reference value in these families.
    n = min(total, budget)
    sample = rng.multivariate_hypergeometric(advance + [population["Drop"]], n, size=SCOUT_REPEATS)[:, :4]
    lo, hi = scout_count_intervals(sample, total, n)
    risk = (divide_top_bottom(lo[:, 0], hi[:, 1:].sum(axis=1), 0.),
            divide_top_bottom(hi[:, 0], lo[:, 1:].sum(axis=1), 1.))
    after_drop = (divide_top_bottom(lo[:, 0], hi[:, 1], 0.), divide_top_bottom(hi[:, 0], lo[:, 1], 1.))
    after_advance = (divide_top_bottom(lo[:, 2], hi[:, 3], 0.), divide_top_bottom(hi[:, 2], lo[:, 3], 1.))
    gap = (after_drop[0] - after_advance[1], after_drop[1] - after_advance[0])
    risk_truth, gap_truth = dd / sum(advance), dd / (dd + dk) - kd / (kd + kk)
    hit = ((risk[0] - 1e-12 <= risk_truth) & (risk_truth <= risk[1] + 1e-12)
           & (gap[0] - 1e-12 <= gap_truth) & (gap_truth <= gap[1] + 1e-12))
    misses, keeps = sample[:, :2].sum(axis=1), sample[:, 2:].sum(axis=1)
    return {"labels": n, "population": total, "draws": SCOUT_REPEATS, "coverage_simulated": float(hit.mean()),
            "expected_width": {"risk": float(np.mean(risk[1]-risk[0])), "gap": float(np.mean(gap[1]-gap[0]))},
            "mean_expert_advances": float((misses + keeps).mean()), "mean_first_misses": float(misses.mean()),
            "chance_both_groups_seen": float(np.mean((misses > 0) & (keeps > 0)))}


def analyze():
    design, comparisons = read_bank()
    targets = design["target_bank"]
    pairs = sorted({r["pair"] for r in comparisons if "P" not in r["pair"]})
    predictions, sensitivity, audits, audit_policies = {}, {}, {}, {}
    scouts = {}
    for pair in pairs:
        outcomes = {r["family"]: r for r in comparisons if r["pair"] == pair and r["arm"] == ARM}
        profiles = read_profiles(design, pair)
        sensitivity[pair] = {}
        for seed in FIT_SEEDS if pair == PAIR else FIT_SEEDS[:1]:
            rows = forecasts(design, outcomes, profiles, Random(seed).sample(targets, len(targets)))
            sensitivity[pair][seed] = {m: summarize([r for r in rows if r["method"] == m]) for m in MODELS}
            if seed == SEED:
                predictions[pair] = rows
        if pair in (PAIR, "JH", "BD"):
            audits[pair] = {}
            audit_policies[pair] = {}
            for budget in AUDIT_BUDGETS:
                family_rows = {f: target_audit(profiles[f], budget) for f in targets}
                audits[pair][budget] = {"families": family_rows, "summary": audit_summary(family_rows)}
                if budget in (40, 60):
                    audit_policies[pair][budget] = {
                        policy: audit_summary({f: target_audit(profiles[f], budget, policy) for f in targets})
                        for policy in ("misses first", "size-adaptive")}
        if pair == PAIR:
            rng = np.random.default_rng(SEED + 200)
            for budget in HUMAN_BUDGETS:
                families = {f: unlabeled_target_scout(profiles[f], budget, rng) for f in targets}
                defined = [r for r in families.values() if r is not None]
                partial = [r for r in defined if r["labels"] < r["population"]]
                scouts[budget] = {"families": families, "summary": {
                    "defined": len(defined),
                    "median_expected_width": {k: median(r["expected_width"][k] for r in defined) for k in ENDPOINTS},
                    "median_human_labels": median(r["labels"] for r in defined),
                    "median_expected_expert_advances": median(r["mean_expert_advances"] for r in defined),
                    "median_expected_first_misses": median(r["mean_first_misses"] for r in defined),
                    "median_chance_both_groups_seen": median(r["chance_both_groups_seen"] for r in defined),
                    "partial_families": len(partial),
                    "partial_median_expected_width": {k: median(r["expected_width"][k] for r in partial)
                                                       if partial else None for k in ENDPOINTS},
                    "partial_median_expected_first_misses": median(r["mean_first_misses"] for r in partial)
                    if partial else None,
                }}
    return {"scope": "Exploratory reuse of the verified 36-family bank, without paid inference",
            "forecast": "Leave one family out, 16 proper-fit and 19 calibration families, nominal 95% joint coverage. Undefined gap always included.",
            "audit": "Fixed budget of Reviewer 2 calls among known expert Advances with Reviewer 1 vote groups already known",
            "seed": SEED, "focal_pair": PAIR, "fit_seeds_for_focal_pair": FIT_SEEDS,
            "predictions": predictions, "prediction_summaries": sensitivity, "audits": audits, "audit_policies": audit_policies,
            "unlabeled_scout": scouts}


def chart(result, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.family"] = "DejaVu Sans"
    ink, muted, teal, rust, blue = "#162c3d", "#475d6f", "#08796f", "#b45e31", "#3b6b8c"
    fig, (history, audit) = plt.subplots(1, 2, figsize=(14.4, 6.3), facecolor="white",
                                        gridspec_kw={"width_ratios": [1.05, 1], "wspace": .45})
    fig.subplots_adjust(left=.176, right=.951, top=.72, bottom=.255)
    fig.text(.055, .926, "What narrowed the intervals on new reviews?", weight="bold", fontsize=24, color=ink)
    fig.text(.055, .863, "Haiku 4.5 → Mistral Nemo on previously evaluated review families", fontsize=11.6, color=muted)
    summary = list(result["prediction_summaries"][PAIR].values())
    names = ("Pooled benchmark", "Vote-nearest reviews", "Vote and criteria neighbors", "Vote-based regression",
             "Vote-cell transport")
    for j, (method, name) in enumerate(zip(MODELS, names)):
        widths = [100 * median(s[method]["median_width"][k] for s in summary) for k in ENDPOINTS]
        for y, width, color in zip((j-.16, j+.16), widths, (blue, teal)):
            history.barh(y, width, height=.26, color=color, zorder=2)
            history.text(width+2, y, f"{width:.1f}", fontsize=8.4, color=ink, va="center")
    history.set(yticks=range(len(names)), yticklabels=names, ylim=(len(names)-.55, -.55))
    history.set_title("Historical forecasts", loc="left", fontsize=12.4, weight="bold", color=ink)
    history.legend(handles=[Patch(facecolor=blue, label="Shared misses"), Patch(facecolor=teal, label="Dependence gap")],
                   bbox_to_anchor=(0, 1.17), loc="lower left", frameon=False, ncol=2,
                   labelcolor=ink, fontsize=9.0, borderaxespad=0.)

    scout = result["unlabeled_scout"]
    adaptive = result["audit_policies"][PAIR][60]["size-adaptive"]["partial_audit_groups"]
    rows = [
        ("300 human labels", scout[300]["summary"]["partial_median_expected_width"]["gap"], rust),
        ("1,200 human labels", scout[1200]["summary"]["partial_median_expected_width"]["gap"], rust),
        ("3,600 human labels", scout[3600]["summary"]["partial_median_expected_width"]["gap"], rust),
        ("60 votes, misses sampled", adaptive["sampled_misses"]["median_expected_gap_width"], teal),
        ("60 votes, all misses audited", adaptive["censused_misses"]["median_expected_gap_width"], teal),
    ]
    for j, (_, width, color) in enumerate(rows):
        audit.barh(j, 100 * width, height=.52, color=color, zorder=2)
        audit.text(100*width + 2, j, f"{100*width:.1f}", va="center", color=ink, fontsize=9)
    audit.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(len(rows)-.55, -.55))
    audit.set_title("Target audits: dependence gap", loc="left", fontsize=12.4, weight="bold", color=ink)
    for ax in (audit, history):
        ax.set(xlim=(0, 171), xticks=[0, 40, 80, 120, 160])
        ax.set_xlabel("Median interval width (percentage points)", color=muted, fontsize=9.7, labelpad=8)
        ax.grid(axis="x", color="#e5edf1", lw=.8, zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5, labelsize=8.6, colors=ink)
    fig.text(.055, .145, "Forecast bars aggregate 11 split replays with nominal 95% joint coverage. Audit bars use median expected widths across partially audited families.",
             color=muted, fontsize=9.1)
    fig.text(.055, .104, "Human-label budgets start from a random sample of all candidates. The Reviewer 2 vote budgets assume expert Advances and Reviewer 1 votes are already known.",
             color=muted, fontsize=9.1)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chart", type=Path)
    args = parser.parse_args()
    result = analyze()
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if args.chart:
        chart(result, args.chart)
