"""Planning benchmarks for source bounds and paired review-level transfer."""
from argparse import ArgumentParser
from math import ceil, comb, sqrt
from pathlib import Path
from statistics import NormalDist

from study import write

Z = NormalDist().inv_cdf


def binomial_probability(n, p, outcomes):
    return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in outcomes)


def exact_one_sided(n, null, alternative, upper, alpha=.05):
    for cutoff in (range(n + 1) if upper else range(n, -1, -1)):
        tail = range(cutoff, n + 1) if upper else range(cutoff + 1)
        size = binomial_probability(n, null, tail)
        if size <= alpha:
            return {"sample": n, "cutoff": cutoff, "size": size,
                    "power": binomial_probability(n, alternative, tail)}
    return {"sample": n, "cutoff": None, "size": 0.0, "power": 0.0}


def gap_required(first_miss, second_miss, tolerance=.03, power=.80, alpha=.05):
    # At true gap zero, the centered sampling error must lie within the margin
    # after allowing for half the 95% interval width in either direction.
    z = Z(1 - alpha / 2) + Z((1 + power) / 2)
    variance_factor = second_miss * (1 - second_miss) / (first_miss * (1 - first_miss))
    return ceil(z**2 * variance_factor / tolerance**2)


def family_required(sd, improvement, power=.80, alpha=.05):
    return ceil(((Z(1 - alpha / 2) + Z(power)) * sd / improvement)**2)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    write(arguments.output, {
        "shared_miss_rate": exact_one_sided(300, .05, .02, upper=False),
        "one_certificate_confirmation": exact_one_sided(60, .70, .85, upper=True),
        "independence_advances_at_80_percent_power": {
            "reviewer1_misses_10_percent": gap_required(.10, .10),
            "reviewer1_misses_5_percent": gap_required(.05, .10),
        },
        "paired_family_transfer": [
            {"paired_sd": sd, "effect_pp_at_60_families":
                (Z(.975) + Z(.80)) * sd / sqrt(60) * 100,
             "families_for_5pp": family_required(sd, .05),
             "families_for_10pp": family_required(sd, .10)}
            for sd in (.20, .30)],
        "scope": ("Approximate normal benchmarks for the gap and paired family transfer. "
                  "The paired variance scenarios do not come from the two pilot reviews."),
    })


if __name__ == "__main__":
    main()
