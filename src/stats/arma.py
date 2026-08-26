"""
ARMA(p, q) next-parity forecaster over the even/odd stream.

Where the Markov layer conditions on the raw last few digits (a categorical
state machine -- 10^k exact states), this fits a genuine linear
time-series model on the recoded parity series (+1 even / -1 odd):
autoregressive terms on its own past values, optionally plus moving-average
terms on the model's own past forecast errors. This is a different failure
mode to guard against than Markov's: Markov can only ever notice a pattern
it has seen enough times as an exact repeated state, while an AR/ARMA model
picks up a smooth linear dependency across the whole window even if that
exact k-digit sequence never once repeated verbatim.

Fitting is deliberately NOT iterative maximum likelihood (what
statsmodels' ARIMA does) -- this runs inside a per-tick evaluation loop
across several symbols, alongside chi-square/z-score/Markov, all of which
are already cheap closed-form recomputations of the whole window every
tick. An optimizer call every tick would be the odd one out. Instead:

- Pure AR(p) (`ma_order=0`, the default) is fit via Yule-Walker: solve the
  p x p Toeplitz system of sample autocovariances for the AR coefficients
  directly -- closed-form, no iteration.
- ARMA(p, q) with q>0 is fit via the two-stage Hannan-Rissanen procedure:
  fit a long AR first to get estimated innovations (proxy residuals), then
  one ordinary-least-squares regression of the series on its own lags AND
  those estimated lagged residuals. Still one linear solve, not a
  likelihood search.

Both are standard textbook alternatives to MLE for exactly this situation
-- cheap enough to redo from scratch every tick on a rolling window of a
few hundred to a thousand points.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import toeplitz

from src.stats.series import parity_series

P_FAIR = 0.5


@dataclass
class ArmaCoeffs:
    ar: list[float]
    ma: list[float]
    intercept: float
    resid_var: float
    fitted_n: int
    last_residuals: list[float] = field(default_factory=list)


@dataclass
class ArmaResult:
    n: int
    p_hat: float
    edge: float
    se: float
    significant: bool
    coeffs: ArmaCoeffs


def _yule_walker(centered: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    """Solve R*phi = r for AR(order) coefficients, R the order x order
    Toeplitz matrix of sample autocovariances 0..order-1, r the vector of
    autocovariances 1..order. Standard Yule-Walker formulation."""
    n = len(centered)
    acov = np.array([np.dot(centered[: n - k], centered[k:]) / n for k in range(order + 1)])
    if acov[0] == 0:
        return np.zeros(order), 0.0
    R = toeplitz(acov[:order])
    r = acov[1 : order + 1]
    try:
        phi = np.linalg.solve(R, r)
    except np.linalg.LinAlgError:
        phi = np.linalg.lstsq(R, r, rcond=None)[0]
    return phi, float(acov[0])


def _fit_ar(x: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit AR(order) via Yule-Walker; return (phi, residuals, resid_var).
    residuals is length n-order, empirically computed (actual fitted value
    vs actual x), aligned to x[order:]."""
    mean = x.mean()
    centered = x - mean
    phi, _ = _yule_walker(centered, order)
    fitted = np.array(
        [sum(phi[j] * centered[t - 1 - j] for j in range(order)) for t in range(order, len(x))]
    )
    residuals = centered[order:] - fitted
    resid_var = float(np.var(residuals)) if len(residuals) > 1 else float(centered.var())
    return phi, residuals, resid_var


def _fit_arma_hannan_rissanen(x: np.ndarray, p: int, q: int, long_ar_order: int) -> ArmaCoeffs | None:
    """Two-stage Hannan-Rissanen ARMA(p, q) fit: a long AR estimates the
    innovation series, then one OLS regression of x_t on
    [x_{t-1..t-p}, e_{t-1..t-q}] where e are those estimated innovations."""
    n = len(x)
    mean = x.mean()
    centered = x - mean

    _, long_resid, _ = _fit_ar(x, long_ar_order)  # long_resid[i] <-> centered[long_ar_order + i]
    offset = long_ar_order
    start = offset + q  # need q lagged estimated residuals available
    if n - start < max(10, p + q + 5):
        return None

    rows = []
    targets = []
    for t in range(start, n):
        ar_lags = [centered[t - 1 - j] for j in range(p)]
        ma_lags = [long_resid[t - offset - 1 - j] for j in range(q)]
        rows.append([1.0] + ar_lags + ma_lags)
        targets.append(centered[t])

    A = np.array(rows)
    b = np.array(targets)
    coeffs, *_ = np.linalg.lstsq(A, b, rcond=None)
    intercept, ar, ma = coeffs[0], list(coeffs[1 : 1 + p]), list(coeffs[1 + p : 1 + p + q])

    fitted = A @ coeffs
    residuals = b - fitted
    resid_var = float(np.var(residuals)) if len(residuals) > 1 else 1.0
    last_residuals = list(residuals[-q:]) if q > 0 else []

    return ArmaCoeffs(
        ar=ar,
        ma=ma,
        intercept=float(intercept + mean * (1 - sum(ar))),
        resid_var=resid_var,
        fitted_n=len(residuals),
        last_residuals=last_residuals,
    )


def fit(digits: list[int], ar_order: int, ma_order: int, min_n: int = 150) -> ArmaCoeffs | None:
    n = len(digits)
    if ar_order < 1 or n < max(min_n, 5 * (ar_order + ma_order + 1)):
        return None
    x = np.array(parity_series(digits), dtype=float)

    if ma_order == 0:
        mean = x.mean()
        phi, residuals, resid_var = _fit_ar(x, ar_order)
        intercept = mean * (1 - sum(phi))
        return ArmaCoeffs(
            ar=list(phi), ma=[], intercept=float(intercept), resid_var=resid_var, fitted_n=len(residuals)
        )

    long_order = max(ar_order + ma_order + 5, 10)
    if n <= long_order + ma_order + 10:
        return None
    return _fit_arma_hannan_rissanen(x, ar_order, ma_order, long_order)


def forecast(digits: list[int], coeffs: ArmaCoeffs, alpha: float, min_fitted_n: int = 50) -> ArmaResult | None:
    """One-step-ahead forecast of the next digit's parity from already-fit
    coefficients (see `fit`). Kept separate from fitting so a caller could,
    in principle, reuse coefficients across several forecasts -- though
    src/ensemble.py currently just calls `evaluate` (fit+forecast together)
    fresh every tick, matching how chi2/zscore/markov are recomputed."""
    n = len(digits)
    p = len(coeffs.ar)
    if n < p:
        return None
    x = np.array(parity_series(digits), dtype=float)

    ar_part = sum(coeffs.ar[j] * x[-1 - j] for j in range(p))
    q = len(coeffs.ma)
    if q > 0 and len(coeffs.last_residuals) >= q:
        ma_part = sum(coeffs.ma[j] * coeffs.last_residuals[-1 - j] for j in range(q))
    else:
        ma_part = 0.0

    x_hat = coeffs.intercept + ar_part + ma_part
    x_hat_clamped = max(min(x_hat, 1.0), -1.0)
    p_hat = min(max((x_hat_clamped + 1.0) / 2.0, 1e-4), 1 - 1e-4)

    # se on the probability scale from the model's own residual variance
    # (parity scale -> probability scale halves it, since x = 2p-1).
    se = max((coeffs.resid_var**0.5) / 2.0, 1e-4)
    edge = p_hat - P_FAIR
    significant = abs(edge) >= 2.0 * se and coeffs.fitted_n >= min_fitted_n

    return ArmaResult(n=n, p_hat=p_hat, edge=edge, se=se, significant=significant, coeffs=coeffs)


def evaluate(
    digits: list[int], ar_order: int, ma_order: int, alpha: float, min_n: int = 150
) -> ArmaResult | None:
    coeffs = fit(digits, ar_order, ma_order, min_n)
    if coeffs is None:
        return None
    return forecast(digits, coeffs, alpha)
