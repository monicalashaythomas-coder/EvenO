"""
One-sample z-test on the proportion of "digit is even" outcomes.

Same shape as digit_over_bot's over_proportion_test, but p_fair is fixed at
0.5 -- exactly 5 of the 10 digits are even -- rather than depending on a
barrier. This IS a directional signal: positive edge favors Even, negative
favors Odd.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

P_FAIR = 0.5  # 5 even digits / 10, always -- no barrier to depend on


@dataclass
class ZScoreResult:
    n: int
    p_hat: float
    p_fair: float
    z: float
    p_value: float  # two-sided
    edge: float  # p_hat - p_fair, signed (positive => favors Even)
    significant: bool


def _normal_sf_two_sided(z: float) -> float:
    """Two-sided p-value from a standard-normal z statistic, no scipy needed."""
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def even_proportion_test(digits: list[int], alpha: float) -> ZScoreResult | None:
    n = len(digits)
    if n < 30:
        return None

    hits = sum(1 for d in digits if d % 2 == 0)
    p_hat = hits / n

    se = math.sqrt(P_FAIR * (1 - P_FAIR) / n)
    if se == 0:
        return None
    z = (p_hat - P_FAIR) / se
    p_value = _normal_sf_two_sided(z)

    return ZScoreResult(
        n=n,
        p_hat=p_hat,
        p_fair=P_FAIR,
        z=z,
        p_value=p_value,
        edge=p_hat - P_FAIR,
        significant=p_value < alpha,
    )
