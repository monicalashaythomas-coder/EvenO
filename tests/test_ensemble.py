"""
Run with: python3 -m pytest tests/test_ensemble.py -q
"""
from __future__ import annotations

import random

from src.digit_buffer import RollingDigitBuffer
from src.ensemble import Direction, Ensemble
from src.stats.markov import MarkovLayer


def make_ensemble(min_models_agreeing: int = 3) -> Ensemble:
    return Ensemble(
        alpha=0.01,
        min_edge=0.03,
        min_edge_sigma_multiple=2.0,
        min_models_agreeing=min_models_agreeing,
        min_markov_state_count=20,
    )


def run_stream(digits: list[int], min_models_agreeing: int = 3):
    buffer = RollingDigitBuffer(maxlen=1000)
    markov = MarkovLayer(orders=(1, 2, 3))
    ensemble = make_ensemble(min_models_agreeing)
    weights = {"zscore": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    trade_count = 0
    total_ticks = 0
    last_result = None
    for d in digits:
        history_before = buffer.window()
        markov.observe(history_before, d)
        buffer.push(d)
        result = ensemble.evaluate("TEST", buffer.window(), markov, weights)
        total_ticks += 1
        if result.should_trade:
            trade_count += 1
        last_result = result
    return trade_count, total_ticks, last_result


def test_uniform_random_rarely_trades() -> None:
    rng = random.Random(123)
    digits = [rng.randint(0, 9) for _ in range(3000)]
    trade_count, total_ticks, _ = run_stream(digits)
    rate = trade_count / total_ticks
    assert rate < 0.02, f"traded too often on pure noise: {rate:.4f} ({trade_count}/{total_ticks})"


def test_strongly_biased_even_stream_eventually_trades_even() -> None:
    rng = random.Random(9)
    digits = []
    for _ in range(3000):
        if rng.random() < 0.85:
            digits.append(rng.choice([0, 2, 4, 6, 8]))
        else:
            digits.append(rng.choice([1, 3, 5, 7, 9]))
    trade_count, total_ticks, last_result = run_stream(digits)
    assert trade_count > 0, "ensemble never fired on a strong, stable even-bias"
    assert last_result is not None
    assert last_result.direction == Direction.EVEN


def test_strongly_biased_odd_stream_eventually_trades_odd() -> None:
    # Same strength of bias, opposite direction -- exercises the
    # bidirectional path digit_over_bot's ensemble doesn't have.
    rng = random.Random(11)
    digits = []
    for _ in range(3000):
        if rng.random() < 0.85:
            digits.append(rng.choice([1, 3, 5, 7, 9]))
        else:
            digits.append(rng.choice([0, 2, 4, 6, 8]))
    trade_count, total_ticks, last_result = run_stream(digits)
    assert trade_count > 0, "ensemble never fired on a strong, stable odd-bias"
    assert last_result is not None
    assert last_result.direction == Direction.ODD


def test_no_trade_without_enough_data() -> None:
    ensemble = make_ensemble()
    markov = MarkovLayer(orders=(1, 2, 3))
    weights = {"zscore": 1.0, "markov_order_1": 1.0, "markov_order_2": 1.0, "markov_order_3": 1.0}
    result = ensemble.evaluate("TEST", [3, 4, 5, 6, 7, 8, 9, 3, 4, 5], markov, weights)
    assert not result.should_trade
    assert "insufficient" in result.reasons[0] or result.combined_edge is None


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
