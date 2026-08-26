"""
Ljung-Box test for joint autocorrelation across multiple lags, applied to
the even/odd parity series.

Where chi-square asks "does the DISTRIBUTION of digits depart from
uniform?" (a marginal, order-agnostic question), Ljung-Box asks "does the
SEQUENCE have serial dependence -- does knowing digit t tell you anything
about digit t+k, for any of several k tested jointly at once?" These are
genuinely different null hypotheses: a stream can be perfectly balanced
5/5 even/odd overall (chi-square sees nothing) while still being strongly
autocorrelated (Ljung-Box catches it), and vice versa.

Like chi-square, this is a GATE, not a directional vote in its own right --
jointly testing lags 1..h answers "is there structure here worth trusting"
but doesn't by itself produce a probability estimate. The ARMA layer
(src/stats/arma.py) is what turns detected autocorrelation into an actual
directional edge; this module's job is to say whether that layer's
structure is likely real rather than sampling noise, and to expose which
single lag is carrying the most of it (`dominant_lag`) so the ensemble can
check that call against its proposed direction.

Q = n(n+2) * sum_{k=1}^{h} r_k^2 / (n-k), asymptotically chi-square(h)
under the null of no autocorrelation up to lag h (Ljung & Box, 1978).
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats as sp_stats

from src.stats.series import parity_series


@dataclass
class LjungBoxResult:
    n: int
    lags: int
    q_stat: float
    p_value: float
    acf: list[float]  # r_1 .. r_lags, sample autocorrelation of the parity series
    dominant_lag: int  # 1-indexed lag with the largest |autocorrelation|
    dominant_direction: float  # signed acf at dominant_lag; >0 => same parity as `dominant_lag` digits ago is favored
    significant: bool


def _sample_acf(x: list[int], lags: int) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    centered = [v - mean for v in x]
    denom = sum(v * v for v in centered)
    if denom == 0:
        return [0.0] * lags
    out = []
    for k in range(1, lags + 1):
        num = sum(centered[t] * centered[t - k] for t in range(k, n))
        out.append(num / denom)
    return out


def joint_autocorrelation_test(digits: list[int], lags: int, alpha: float) -> LjungBoxResult | None:
    n = len(digits)
    # Estimating `lags` separate correlations needs more data per lag than a
    # single proportion does -- same "don't trust a thin sample" discipline
    # as chi_square.py's n<30 floor, just scaled up for the extra lags.
    if lags < 1 or n < max(50, 10 * lags):
        return None

    series = parity_series(digits)
    acf = _sample_acf(series, lags)

    q_stat = n * (n + 2) * sum((r**2) / (n - k) for k, r in enumerate(acf, start=1))
    p_value = float(sp_stats.chi2.sf(q_stat, df=lags))

    dominant_lag = max(range(1, lags + 1), key=lambda k: abs(acf[k - 1]))
    dominant_direction = acf[dominant_lag - 1]

    return LjungBoxResult(
        n=n,
        lags=lags,
        q_stat=float(q_stat),
        p_value=p_value,
        acf=acf,
        dominant_lag=dominant_lag,
        dominant_direction=dominant_direction,
        significant=p_value < alpha,
    )
