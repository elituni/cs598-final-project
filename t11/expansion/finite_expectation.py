"""Calculate exact expected interval widths for two matched predeployment audits."""

from functools import lru_cache
from math import comb, fsum, isclose
from collections import defaultdict

from pilot_allocation import allocations, certify
from study import decision_outcome


def hypergeom_support(population, positives, sample):
    if not 0 <= positives <= population or not 0 <= sample <= population:
        raise ValueError("Hypergeometric counts outside their finite frame")
    denominator = comb(population, sample)
    lower = max(0, sample - (population - positives))
    upper = min(positives, sample)
    return [(k, comb(positives, k) * comb(population - positives, sample - k) / denominator)
            for k in range(lower, upper + 1)]


@lru_cache(maxsize=120000)
def interval_count(observed, population, sample, tail_alpha):
    _, low, high = certify.cell_count(observed, population, sample, tail_alpha)
    return low, high


def expected_count_width(population, positives, sample, tail_alpha):
    terms = []
    for k, weight in hypergeom_support(population, positives, sample):
        low, high = interval_count(k, population, sample, tail_alpha)
        terms.append(weight * (high - low))
    return fsum(terms)


def conditional_expected_width(sizes, positives, draws, alpha):
    # Use the same simultaneous finite-population construction in both arms.
    uncertain = sum(draw < size for draw, size in zip(draws, sizes))
    tail_alpha = alpha / (2 * max(1, uncertain))
    widths = [expected_count_width(n, k, a, tail_alpha)
              for n, k, a in zip(sizes, positives, draws)]
    shared_miss = widths[0] / sum(sizes)
    dependence = (fsum(w / n for w, n in zip(widths, sizes)) if min(sizes) > 0 else None)
    return {"gap": dependence, "shared_miss": shared_miss}


def compare(sizes, positives, budget, alpha=.05):
    """Return width expectations over both audit designs for a fixed Advance census.

    The first group is Reviewer 1's misses. The second is its correct Advances.
    The budget counts Reviewer 2 calls only. Conditional on the selected counts
    in each group, the uniform audit has the same within-group sampling law.
    """
    if len(sizes) != 2 or len(positives) != 2 or not 0 < alpha < 1:
        raise ValueError("Expected two Reviewer 1 groups and alpha strictly between zero and one")
    if any(not 0 <= p <= n for n, p in zip(sizes, positives)):
        raise ValueError("Shared misses exceed their group size")
    balanced_draws = allocations(sizes, budget)
    balanced = conditional_expected_width(sizes, positives, balanced_draws, alpha)
    laws = [(conditional_expected_width(sizes, positives, (k, budget - k), alpha), weight)
            for k, weight in hypergeom_support(sum(sizes), sizes[0], budget)]
    uniform = {metric: fsum(answer[metric] * weight for answer, weight in laws)
               if balanced[metric] is not None else None for metric in balanced}
    return {"balanced": balanced, "uniform": uniform}


def gap_decision(low, high, tolerance):
    def below(a, b):
        return a < b and not isclose(a, b, rel_tol=0, abs_tol=1e-12)

    if below(tolerance, low):
        return "meaningful_positive_dependence"
    if below(high, -tolerance):
        return "meaningful_negative_dependence"
    if below(-tolerance, low) and below(high, tolerance):
        return "practically_independent"
    return "inconclusive"


def decision_probability(sizes, positives, draws, alpha, tolerance, reference_status):
    uncertain = sum(draw < size for draw, size in zip(draws, sizes))
    tail = alpha / (2 * max(1, uncertain))
    supports = []
    for size, total, draw in zip(sizes, positives, draws):
        options = []
        for count, probability in hypergeom_support(size, total, draw):
            low, high = interval_count(count, size, draw, tail)
            options.append((low / size, high / size, probability))
        supports.append(options)
    return fsum(a_p * b_p for a_lo, a_hi, a_p in supports[0] for b_lo, b_hi, b_p in supports[1]
                if gap_decision(a_lo - b_hi, a_hi - b_lo, tolerance) == reference_status)


def compare_correct_decisions(sizes, positives, budget, alpha=.05, tolerance=.03):
    """Expected share of correct decisive gap conclusions at the same audit budget."""
    balanced_draws = allocations(sizes, budget)
    if any(not 0 <= total <= size for size, total in zip(sizes, positives)):
        raise ValueError("Reviewer 2 misses must lie within the group")
    if min(sizes) == 0:
        return {"truth": "inconclusive", "uniform": 0.0, "balanced": 0.0}
    gap = positives[0] / sizes[0] - positives[1] / sizes[1]
    truth = gap_decision(gap, gap, tolerance)
    if truth == "inconclusive":
        return {"truth": truth, "uniform": 0.0, "balanced": 0.0}
    balanced = decision_probability(sizes, positives, balanced_draws, alpha, tolerance, truth)
    uniform = fsum(weight * decision_probability(sizes, positives, (k, budget-k), alpha, tolerance, truth)
                   for k, weight in hypergeom_support(sum(sizes), sizes[0], budget))
    return {"truth": truth, "uniform": uniform, "balanced": balanced}


def action(risk_low, risk_high, gap_status, cap):
    if risk_low > cap or gap_status.startswith("meaningful_"):
        return "reject"
    if risk_high <= cap and gap_status == "practically_independent":
        return "admit"
    return "abstain"


def audit_outcomes(sizes, positives, budget, alpha=.05, tolerance=.03, cap=.05):
    """Enumerate gate decisions and joint coverage under each matched audit."""
    if min(sizes) == 0:
        raise ValueError("Both Reviewer 1 groups are required for this dependence cohort")
    balanced_draws = allocations(sizes, budget)
    population = sum(sizes)
    true_gap = positives[0] / sizes[0] - positives[1] / sizes[1]
    true_risk = positives[0] / population
    true_gap_status = gap_decision(true_gap, true_gap, tolerance)
    true_action = action(true_risk, true_risk, true_gap_status, cap)

    def accumulate(draws, allocation_weight, counts):
        uncertain = sum(draw < size for draw, size in zip(draws, sizes))
        tail = alpha / (2 * max(1, uncertain))
        supports = [[(*interval_count(k, size, draw, tail), p)
                     for k, p in hypergeom_support(size, number, draw)]
                    for size, number, draw in zip(sizes, positives, draws)]
        for low_d, high_d, probability_d in supports[0]:
            risk_low, risk_high = low_d / population, high_d / population
            covers_risk = risk_low - 1e-12 <= true_risk <= risk_high + 1e-12
            for low_k, high_k, probability_k in supports[1]:
                lo = low_d / sizes[0] - high_k / sizes[1]
                hi = high_d / sizes[0] - low_k / sizes[1]
                probability = allocation_weight * probability_d * probability_k
                prediction = action(risk_low, risk_high, gap_decision(lo, hi, tolerance), cap)
                counts[decision_outcome(prediction, true_action)] += probability
                if covers_risk and lo - 1e-12 <= true_gap <= hi + 1e-12:
                    counts["joint_cover"] += probability

    balanced, uniform = defaultdict(float), defaultdict(float)
    accumulate(balanced_draws, 1.0, balanced)
    for k, probability in hypergeom_support(population, sizes[0], budget):
        accumulate((k, budget - k), probability, uniform)
    return {"truth": true_action, "uniform": dict(uniform), "balanced": dict(balanced)}
