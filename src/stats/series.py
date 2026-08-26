"""
Shared series transform for the autocorrelation-based intelligence layer
(Ljung-Box, ARMA, runs test) -- all three read the SAME recoding of the
digit stream: parity as +1 (even) / -1 (odd), instead of 0/1.

Centering at zero this way (rather than 0/1) is what the underlying math in
each of those modules assumes -- sample autocorrelation, Yule-Walker, and
run-length statistics are all defined in terms of a series that swings
around zero, not one that's always non-negative.
"""
from __future__ import annotations


def parity_series(digits: list[int]) -> list[int]:
    """+1 for even digits, -1 for odd -- the same digit stream the Markov
    layer and z-score test read, just recoded for signed-series math."""
    return [1 if d % 2 == 0 else -1 for d in digits]
