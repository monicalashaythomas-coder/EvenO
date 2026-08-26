"""
Run with: python3 -m pytest tests/test_stats.py -q
No network required -- everything here is synthetic digit sequences.
"""
from __future__ import annotations

import random

from src.digit_buffer import RollingDigitBuffer
from src.stats.chi_square import goodness_of_fit
from src.stats.markov import MarkovLayer
from src.stats.zscore import even_proportion_test


def uniform_digits(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(0, 9) for _ in range(n)]


def biased_even_digits(n: int, seed: int, p_even: float) -> list[int]:
    """Digits where P(digit is even) = p_even, uniform within each side."""
    rng = random.Random(seed)
    even_pool = [0, 2, 4, 6, 8]
    odd_pool = [1, 3, 5, 7, 9]
    out = []
    for _ in range(n):
        if rng.random() < p_even:
            out.append(rng.choice(even_pool))
        else:
            out.append(rng.choice(odd_pool))
    return out


def test_chi_square_uniform_mostly_not_significant() -> None:
    false_positives = 0
    trials = 200
    for seed in range(trials):
        digits = uniform_digits(1000, seed)
        result = goodness_of_fit(digits, alpha=0.01)
        assert result is not None
        if result.significant:
            false_positives += 1
    rate = false_positives / trials
    assert rate < 0.05, f"false positive rate too high: {rate}"


def test_chi_square_detects_strong_bias() -> None:
    digits = biased_even_digits(1000, seed=1, p_even=0.85)
    result = goodness_of_fit(digits, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.even_direction_score > 0


def test_zscore_uniform_rarely_significant() -> None:
    false_positives = 0
    trials = 300
    for seed in range(trials):
        digits = uniform_digits(1000, seed + 5000)
        result = even_proportion_test(digits, alpha=0.01)
        assert result is not None
        if result.significant:
            false_positives += 1
    rate = false_positives / trials
    assert rate < 0.05, f"false positive rate too high: {rate}"


def test_zscore_detects_bias_direction() -> None:
    digits = biased_even_digits(1000, seed=2, p_even=0.85)
    result = even_proportion_test(digits, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.edge > 0


def test_zscore_odd_bias_gives_negative_edge() -> None:
    digits = biased_even_digits(1000, seed=4, p_even=0.15)  # mostly odd
    result = even_proportion_test(digits, alpha=0.01)
    assert result is not None
    assert result.significant
    assert result.edge < 0


def test_zscore_fair_data_gives_near_zero_edge() -> None:
    digits = biased_even_digits(2000, seed=3, p_even=0.50)  # exactly fair
    result = even_proportion_test(digits, alpha=0.01)
    assert result is not None
    assert abs(result.edge) < 0.05


def test_markov_layer_learns_biased_transition() -> None:
    # Build a stream where, whenever the previous digit is even, the next
    # digit is heavily biased to also be even; whenever odd, biased odd.
    # The pools must leak a little of the opposite parity, or conditioning
    # on parity while drawing from a parity-pure pool creates an absorbing
    # chain that can never flip once it lands on either side.
    rng = random.Random(42)
    digits: list[int] = [rng.randint(0, 9)]
    for _ in range(5000):
        prev = digits[-1]
        if prev % 2 == 0:
            nxt = rng.choice([0, 2, 4, 6, 8, 0, 2, 4, 1, 3])  # mostly even, small odd leak
        else:
            nxt = rng.choice([1, 3, 5, 7, 9, 1, 3, 5, 0, 2])  # mostly odd, small even leak
        digits.append(nxt)

    layer = MarkovLayer(orders=(1, 2, 3))
    history: list[int] = []
    for d in digits:
        layer.observe(history, d)
        history.append(d)

    est_even = layer.predict_per_order(history=[0], min_count=10)[1]  # last digit 0 (even) -> expect even-bias
    est_odd = layer.predict_per_order(history=[1], min_count=10)[1]  # last digit 1 (odd) -> expect odd-bias

    assert est_even is not None and est_odd is not None
    p_even_given_even = est_even.p_even()
    p_even_given_odd = est_odd.p_even()
    assert p_even_given_even > 0.6, p_even_given_even
    assert p_even_given_odd < 0.4, p_even_given_odd


def test_markov_backoff_falls_back_when_state_unseen() -> None:
    layer = MarkovLayer(orders=(1, 2, 3))
    history: list[int] = []
    rng = random.Random(7)
    for _ in range(200):
        d = rng.randint(0, 9)
        layer.observe(history, d)
        history.append(d)
    per_order = layer.predict_per_order(history=[1, 2, 3], min_count=30)
    assert per_order[3] is None
    backoff = layer.predict_backoff(history=[1, 2, 3], min_count=30)
    assert backoff.order in (0, 1, 2)


def test_rolling_buffer_window_and_full() -> None:
    buf = RollingDigitBuffer(maxlen=10)
    for i in range(15):
        buf.push(i % 10)
    assert buf.full()
    assert len(buf.window()) == 10
    assert len(buf.window(5)) == 5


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
