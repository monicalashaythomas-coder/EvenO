"""
Turns an ensemble "should_trade" result into an actual Deriv contract
purchase -- Even/Odd variant. Same EV-conservative logic as
digit_over_bot's executor.py (see that file's docstring): the live quoted
payout is checked against `p_fair + combined_edge - combined_se`, one
standard error worse than the point estimate, never the raw point
estimate.

The one real difference: contract_type is chosen per-trade from the
ensemble's direction (DIGITEVEN or DIGITODD), not hardcoded, and no
barrier is ever sent.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from src.deriv_client import DerivClient
from src.ensemble import Direction, EnsembleResult

logger = logging.getLogger("executor")


@dataclass
class TradeAttempt:
    executed: bool
    reason: str
    contract_id: int | None = None
    stake: float | None = None
    payout: float | None = None
    conservative_p: float | None = None
    expected_value: float | None = None
    duration_ticks: int | None = None
    direction: Direction | None = None


def _round_up_to_cents(price: float) -> float:
    """Deriv rejects buy prices with more than 2 decimal places ('Price
    provided can not have more than 2 decimal places'). ask_price *
    (1 + slippage%) is an arbitrary float (e.g. 0.35 * 1.05 = 0.3675) that
    almost never lands on a clean cent. Round UP, not to nearest/down --
    this value is a max-acceptable-price ceiling for slippage tolerance,
    so rounding up preserves (or slightly widens) that allowance; rounding
    down or to-nearest could silently shrink it below what was intended
    and cause spurious rejections on completely legitimate price moves.
    """
    return math.ceil(price * 100) / 100


class Executor:
    def __init__(
        self,
        client: DerivClient,
        stake: float,
        currency: str,
        duration_ticks: int,
        max_price_slippage_pct: float,
        min_ev_margin: float = 0.0,
    ) -> None:
        self.client = client
        self.stake = stake
        self.currency = currency
        self.duration_ticks = duration_ticks
        self.max_price_slippage_pct = max_price_slippage_pct
        self.min_ev_margin = min_ev_margin

    async def try_execute(
        self, result: EnsembleResult, duration_ticks: int | None = None, stake: float | None = None
    ) -> TradeAttempt:
        if result.combined_edge is None or result.combined_se is None or result.direction is None:
            return TradeAttempt(executed=False, reason="no combined estimate")

        duration = duration_ticks if duration_ticks is not None else self.duration_ticks
        trade_stake = stake if stake is not None else self.stake

        # Conservative probability of THIS trade's direction winning, one SE
        # worse than the point estimate, floored at p_fair (0.5) -- same
        # discipline as digit_over_bot, just using |edge| since either
        # direction can fire here.
        conservative_p = max(result.p_fair, result.p_fair + abs(result.combined_edge) - result.combined_se)
        contract_type = "DIGITEVEN" if result.direction == Direction.EVEN else "DIGITODD"

        try:
            proposal = await self.client.proposal(
                symbol=result.symbol,
                contract_type=contract_type,
                amount=trade_stake,
                currency=self.currency,
                duration_ticks=duration,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: proposal failed: %s", result.symbol, exc)
            return TradeAttempt(executed=False, reason=f"proposal failed: {exc}", duration_ticks=duration)

        payout = float(proposal["payout"])
        ask_price = float(proposal["ask_price"])
        proposal_id = proposal["id"]

        expected_value = conservative_p * payout - ask_price
        if expected_value <= self.min_ev_margin * ask_price:
            return TradeAttempt(
                executed=False,
                reason=(
                    f"EV {expected_value:.4f} (conservative p={conservative_p:.3f}, "
                    f"payout={payout:.2f}, stake={ask_price:.2f}) does not clear margin"
                ),
                payout=payout,
                conservative_p=conservative_p,
                expected_value=expected_value,
                duration_ticks=duration,
                direction=result.direction,
            )

        try:
            max_price = _round_up_to_cents(ask_price * (1 + self.max_price_slippage_pct / 100))
            buy_resp = await self.client.buy(proposal_id, price=max_price)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: buy failed: %s", result.symbol, exc)
            return TradeAttempt(executed=False, reason=f"buy failed: {exc}", duration_ticks=duration)

        contract_id = int(buy_resp["contract_id"])
        logger.info(
            "%s: BOUGHT %s duration=%dt contract_id=%s stake=%.2f payout=%.2f "
            "conservative_p=%.3f EV=%.4f",
            result.symbol, contract_type, duration, contract_id, ask_price, payout, conservative_p, expected_value,
        )
        return TradeAttempt(
            executed=True,
            reason="executed",
            contract_id=contract_id,
            stake=ask_price,
            payout=payout,
            conservative_p=conservative_p,
            expected_value=expected_value,
            duration_ticks=duration,
            direction=result.direction,
        )
