"""Exact count bounds for sampling without replacement."""

import math


def hypergeom_cdf(observed, population, positives, sample):
    lower = max(0, sample + positives - population)
    upper = min(observed, sample, positives)
    numerator = sum(math.comb(positives, i) * math.comb(population - positives, sample - i)
                    for i in range(lower, upper + 1))
    return numerator / math.comb(population, sample)


def upper_count(observed, population, sample, alpha):
    """Invert the lower tail of an SRS without replacement for a one-sided bound."""
    if (type(population) is not int or type(sample) is not int or type(observed) is not int
            or not 0 <= observed <= sample <= population or not 0 < alpha < 1):
        raise ValueError("Require integer 0 <= observed <= sample <= population and 0 < alpha < 1")
    low, high = observed, population - (sample - observed)
    while low < high:
        middle = (low + high + 1) // 2
        if hypergeom_cdf(observed, population, middle, sample) >= alpha:
            low = middle
        else:
            high = middle - 1
    return low


def lower_count(observed, population, sample, alpha):
    return population - upper_count(sample - observed, population, sample, alpha)
