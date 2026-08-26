"""
Wald-Wolfowitz runs test on the even/odd parity series.

A narrower, more specific question than Ljung-Box: not "is there
autocorrelation at any of several lags" but "does the LENGTH of same-parity
streaks match what pure chance produces, given the observed even/odd
split?" Too FEW runs than chance means the stream has short-run momentum --
once it lands on even, it tends to stay there a beat longer than chance
would. Too MANY runs means the opposite -- alternation, where the process
actively favors flipping parity tick to tick.

Like chi-square and Ljung-Box, this is a GATE: it flags whether momentum or
alternation is significantly present, and which one -- but the ensemble
only credits it as agreement when that call lines up with the direction
the quantitative votes (zscore/markov/arma) already settled on. It doesn't
enter the inverse-variance edge combination itself, since "streak longer
than chance" isn't naturally expressed as an independent probability
estimate the way a proportion or a model forecast is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.stats.series import parity_series


@dataclass
class RunsTestResult:
    n: int
    n_even: int
    n_odd: int
    runs: int
    expected_runs: float
    se_runs: float
    z: float
    p_value: float
    predicted_even: bool  # which parity the momentum/alternation call favors for the NEXT digit
    significant: bool


def _normal_sf_two_sided(z: float) -> float:
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))


def runs_test(digits: list[int], alpha: float) -> RunsTestResult | None:
    n = len(digits)
    if n < 30:
        return None

    series = parity_series(digits)
    n_even = sum(1 for v in series if v == 1)
    n_odd = n - n_even
    if n_even == 0 or n_odd == 0:
        # No variation at all (every digit the same parity) -- the runs
        # formula divides by n_even*n_odd, and there's nothing to test.
        return None

    runs = 1
    for i in range(1, n):
        if series[i] != series[i - 1]:
            runs += 1

    expected_runs = (2.0 * n_even * n_odd) / n + 1.0
    variance_num = 2.0 * n_even * n_odd * (2.0 * n_even * n_odd - n)
    variance_den = (n**2) * (n - 1)
    if variance_den == 0 or variance_num <= 0:
        return None
    se_runs = math.sqrt(variance_num / variance_den)
    if se_runs == 0:
        return None

    z = (runs - expected_runs) / se_runs
    p_value = _normal_sf_two_sided(z)

    last_even = series[-1] == 1
    if z < 0:
        # fewer runs than chance -> momentum -> bet the streak continues
        predicted_even = last_even
    else:
        # more runs than chance -> alternation -> bet it flips
        predicted_even = not last_even

    return RunsTestResult(
        n=n,
        n_even=n_even,
        n_odd=n_odd,
        runs=runs,
        expected_runs=expected_runs,
        se_runs=se_runs,
        z=z,
        p_value=p_value,
        predicted_even=predicted_even,
        significant=p_value < alpha,
    )
