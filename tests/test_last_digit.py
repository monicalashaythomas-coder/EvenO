"""
Regression test for the last_digit() trailing-zero bug.

Run with: python3 -m pytest tests/test_last_digit.py -q
"""
from __future__ import annotations

from src.bot import _decimals_from_pip_size, last_digit


def test_trailing_zero_is_read_correctly_with_pip_size() -> None:
    # str(9327.52) == "9327.52" -- Python drops the trailing zero, so the
    # old str(quote)[-1] implementation misread this as digit 2, not 0.
    assert last_digit(9327.520, pip_size=0.001) == 0
    assert last_digit(9327.50, pip_size=0.01) == 0


def test_non_zero_last_digit_still_correct() -> None:
    assert last_digit(9327.523, pip_size=0.001) == 3
    assert last_digit(9327.57, pip_size=0.01) == 7


def test_falls_back_to_str_when_no_pip_size_given() -> None:
    # Legacy behavior preserved as an explicit fallback, not a silent default.
    assert last_digit(9327.523) == 3


def test_decimals_from_pip_size() -> None:
    assert _decimals_from_pip_size(0.01) == 2
    assert _decimals_from_pip_size(0.001) == 3
    assert _decimals_from_pip_size(0.1) == 1
    assert _decimals_from_pip_size(0) == 0
    assert _decimals_from_pip_size(None) == 0
