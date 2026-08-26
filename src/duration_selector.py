"""
Monte-Carlo-guided duration selection -- Even/Odd variant.

Identical mechanism to digit_over_bot's select_duration (block bootstrap
over the recent digit window, see that file's docstring for the full
rationale). The only change is the hit test: "is the digit k ticks out
even/odd" instead of "is it > barrier", and the direction is passed in
explicitly since Even/Odd is bidirectional (digit_over_bot only ever
tests Over).
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class DurationChoice:
    duration_ticks: int
    win_prob: float
    per_candidate: dict[int, float]


def select_duration(
    digits_window: list[int],
    candidates: list[int],
    want_even: bool,
    n_samples: int = 500,
    block_size: int = 10,
    rng: random.Random | None = None,
) -> DurationChoice | None:
    """Block-bootstrap the recent digit window forward `n_samples` times and
    pick whichever candidate duration has the highest simulated P(win) for
    the given direction (want_even=True checks for an even digit, False
    checks for odd).

    Returns None if the window is too short to bootstrap meaningfully (the
    caller should fall back to a fixed default duration in that case).
    """
    if not candidates:
        return None
    max_k = max(candidates)
    if block_size < 1 or len(digits_window) < max(2 * block_size, max_k, 1):
        return None

    rng = rng or random.Random()
    hits = {k: 0 for k in candidates}

    for _ in range(n_samples):
        path: list[int] = []
        while len(path) < max_k:
            start = rng.randrange(0, len(digits_window) - block_size + 1)
            path.extend(digits_window[start : start + block_size])
        for k in candidates:
            is_even = path[k - 1] % 2 == 0
            if is_even == want_even:
                hits[k] += 1

    per_candidate = {k: hits[k] / n_samples for k in candidates}
    best_k = max(per_candidate, key=per_candidate.get)
    return DurationChoice(duration_ticks=best_k, win_prob=per_candidate[best_k], per_candidate=per_candidate)
