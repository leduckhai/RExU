"""Paired accuracy tests for route recovery."""

from scipy.stats import binomtest


def wilson_ci(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    interval = binomtest(successes, total).proportion_ci(confidence_level=0.95, method="wilson")
    return float(interval.low), float(interval.high)


def mcnemar(b: int, c: int) -> dict[str, float]:
    """Two-sided exact McNemar test on the discordant pairs."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be nonnegative.")
    p = binomtest(b, b + c, p=0.5).pvalue if b + c else 1.0
    return {"p_value": float(p)}
