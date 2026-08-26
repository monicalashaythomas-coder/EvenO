"""
Chi-square goodness-of-fit test for the last-digit distribution.

Same test as digit_over_bot's version -- "does the observed digit
distribution in this window depart from uniform by more than sampling
noise explains?" It is a GATE, not a directional signal. The only
difference from the Over/Under version is the direction split: instead of
"digits > barrier" vs "digits <= barrier", this splits on parity -- Even
(0,2,4,6,8) vs Odd (1,3,5,7,9), an even 5/5 split instead of Over/Under's
barrier-dependent split.
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats as sp_stats

EVEN_DIGITS = (0, 2, 4, 6, 8)
ODD_DIGITS = (1, 3, 5, 7, 9)


@dataclass
class ChiSquareResult:
    n: int
    chi2_stat: float
    p_value: float
    df: int
    residuals: list[float]  # standardized residual per digit, index 0-9
    even_direction_score: float  # >0 => excess mass on the "even" side
    significant: bool


def goodness_of_fit(digits: list[int], alpha: float) -> ChiSquareResult | None:
    n = len(digits)
    if n < 30:
        # Same rationale as digit_over_bot: expected counts get too thin
        # below n=30 (already only 3/cell there) to trust the test.
        return None

    observed = [0] * 10
    for d in digits:
        observed[d] += 1
    expected = n / 10.0

    chi2_stat, p_value = sp_stats.chisquare(observed, f_exp=[expected] * 10)
    residuals = [(o - expected) / (expected**0.5) for o in observed]

    even_score = sum(residuals[d] for d in EVEN_DIGITS) / len(EVEN_DIGITS)
    odd_score = sum(residuals[d] for d in ODD_DIGITS) / len(ODD_DIGITS)
    # Positive => the "even" bucket is carrying more excess mass than the
    # "odd" bucket, i.e. structure (if real) favors an Even bet.
    even_direction_score = even_score - odd_score

    return ChiSquareResult(
        n=n,
        chi2_stat=chi2_stat,
        p_value=p_value,
        df=9,
        residuals=residuals,
        even_direction_score=even_direction_score,
        significant=p_value < alpha,
    )
