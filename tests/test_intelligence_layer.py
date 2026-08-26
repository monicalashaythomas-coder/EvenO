"""
Run with: python3 -m pytest tests/test_intelligence_layer.py -q
No network required -- everything here is synthetic digit sequences,
same style as tests/test_stats.py.
"""
from __future__ import annotations

import random

from src.stats.arma import evaluate as arma_evaluate
from src.stats.arma import fit as arma_fit
from src.stats.ljung_box import joint_autocorrelation_test
from src.stats.runs_test import runs_test


def uniform_digits(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(0, 9) for _ in range(n)]


def ar1_parity_digits(n: int, seed: int, phi: float) -> list[int]:
    """Digits whose PARITY follows an AR(1) process: state_t = phi*state_{t-1}
    + noise, then thresholded to even/odd. phi>0 => momentum (streaky),
    phi<0 => alternation. Digit value within a parity is uniform over that
    parity's 5 values, so this only injects structure into evenness, not
    into anything chi-square/zscore would need (roughly balanced overall)."""
    rng = random.Random(seed)
    even_pool = [0, 2, 4, 6, 8]
    odd_pool = [1, 3, 5, 7, 9]
    state = 0.0
    digits = []
    for _ in range(n):
        state = phi * state + rng.gauss(0, 1)
        if state > 0:
            digits.append(rng.choice(even_pool))
        else:
            digits.append(rng.choice(odd_pool))
    return digits


def test_ljung_box_uniform_mostly_not_significant() -> None:
    false_positives = 0
    trials = 100
    for seed in range(trials):
        digits = uniform_digits(500, seed + 100)
        result = joint_autocorrelation_test(digits, lags=10, alpha=0.01)
        assert result is not None
        if result.significant:
            false_positives += 1
    rate = false_positives / trials
    assert rate < 0.08, f"false positive rate too high: {rate}"


def test_ljung_box_detects_momentum_autocorrelation() -> None:
    digits = ar1_parity_digits(2000, seed=1, phi=0.6)
    result = joint_autocorrelation_test(digits, lags=10, alpha=0.01)
    assert result is not None
    assert result.significant
    # Momentum (phi>0) => lag-1 (or nearby) autocorrelation should be positive.
    assert result.acf[0] > 0


def test_ljung_box_returns_none_below_min_sample() -> None:
    assert joint_autocorrelation_test([1, 2, 3], lags=10, alpha=0.01) is None


def test_runs_test_uniform_mostly_not_significant() -> None:
    false_positives = 0
    trials = 200
    for seed in range(trials):
        digits = uniform_digits(500, seed + 200)
        result = runs_test(digits, alpha=0.01)
        assert result is not None
        if result.significant:
            false_positives += 1
    rate = false_positives / trials
    assert rate < 0.05, f"false positive rate too high: {rate}"


def test_runs_test_detects_momentum_and_predicts_repeat() -> None:
    digits = ar1_parity_digits(2000, seed=2, phi=0.7)
    result = runs_test(digits, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.z < 0  # fewer runs than chance -> momentum
    last_even = digits[-1] % 2 == 0
    assert result.predicted_even == last_even


def test_runs_test_detects_alternation_and_predicts_flip() -> None:
    digits = ar1_parity_digits(2000, seed=3, phi=-0.7)
    result = runs_test(digits, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.z > 0  # more runs than chance -> alternation
    last_even = digits[-1] % 2 == 0
    assert result.predicted_even != last_even


def test_arma_ar_only_fits_and_forecasts_on_uniform_noise() -> None:
    digits = uniform_digits(1000, seed=42)
    result = arma_evaluate(digits, ar_order=3, ma_order=0, alpha=0.01, min_n=150)
    assert result is not None
    assert 0.0 < result.p_hat < 1.0
    assert not result.significant  # pure noise shouldn't clear 2 SE reliably


def test_arma_detects_momentum_direction() -> None:
    digits = ar1_parity_digits(3000, seed=5, phi=0.6)
    result = arma_evaluate(digits, ar_order=3, ma_order=0, alpha=0.01, min_n=150)
    assert result is not None
    last_even = digits[-1] % 2 == 0
    predicted_even = result.p_hat > 0.5
    assert predicted_even == last_even


def test_arma_returns_none_below_min_sample() -> None:
    assert arma_fit([1, 2, 3, 4, 5], ar_order=3, ma_order=0, min_n=150) is None


def test_arma_with_ma_component_fits() -> None:
    digits = ar1_parity_digits(3000, seed=6, phi=0.5)
    result = arma_evaluate(digits, ar_order=2, ma_order=1, alpha=0.01, min_n=150)
    assert result is not None
    assert 0.0 < result.p_hat < 1.0


if __name__ == "__main__":
    import sys
    import traceback

    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
