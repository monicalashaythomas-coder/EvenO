from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Any

from src.config import Settings
from src.deriv_client import DerivClient
from src.digit_buffer import RollingDigitBuffer
from src.duration_selector import select_duration
from src.ensemble import Direction, Ensemble, EnsembleResult, describe
from src.executor import Executor, TradeAttempt
from src.learner import Learner
from src.martingale import MartingaleStaking
from src.pnl_ledger import PnLLedger
from src.risk import RiskManager
from src.stats.markov import MarkovLayer
from src.storage.supabase_client import SupabaseStore

logger = logging.getLogger("bot")

LOG_EVERY_N_EVALUATIONS = 20  # sample non-trade evaluations to Supabase to bound write volume
MARKOV_SAVE_INTERVAL_S = 60  # how often cumulative markov counts get flushed to Supabase


def _decimals_from_pip_size(pip_size: float) -> int:
    """Deriv's pip_size is always a clean power of ten (0.1, 0.01, 0.001, ...),
    so this is exact -- unlike inferring decimal places from a formatted
    string, which is exactly the kind of float-repr trap this function
    exists to avoid elsewhere."""
    if not pip_size or pip_size <= 0:
        return 0
    return max(0, round(-math.log10(pip_size)))


def last_digit(quote: float | str, pip_size: float | None = None) -> int:
    """Extract the last decimal digit of a Deriv quote.

    BUG (fixed): this used to do `int(f"{quote}"[-1])`, i.e. read the last
    character of Python's default float repr. Python drops trailing zeros
    when stringifying a float (`f"{9327.520}"` -> "9327.52"), so any tick
    whose true last digit was 0 got silently misread as the digit before
    it. That undercounts one of the five even digits on every symbol, on
    every tick -- which mechanically biases the whole even/odd count
    toward odd, independent of anything the market is doing. It doesn't
    show up as noise; it shows up as a suspiciously *unanimous* bias,
    which is exactly what the logs showed.

    Fix: format the quote to the symbol's actual quoted precision
    (`pip_size`, which Deriv sends alongside every tick and in
    ticks_history) before reading the last character, so a true trailing
    zero survives. Falls back to the old str(quote) behavior only if no
    pip_size is available (e.g. malformed/legacy payload) -- callers
    should always pass pip_size in normal operation.
    """
    if pip_size is not None:
        decimals = _decimals_from_pip_size(pip_size)
        s = f"{float(quote):.{decimals}f}"
    else:
        s = f"{quote}"
    return int(s[-1])


@dataclass
class PendingPrediction:
    per_model_p_even: dict[str, float | None]
    p_fair: float
    combined_p_even: float | None
    result: EnsembleResult


class DigitEvenOddBot:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        t = settings.trading
        self.client = DerivClient(settings.deriv.app_id, settings.deriv.api_token, settings.deriv.endpoint)
        self.store = SupabaseStore(settings.supabase.url, settings.supabase.service_key, settings.supabase.enabled)
        self.risk = RiskManager(
            starting_balance=100.0,  # overwritten by an authorize/balance call in start()
            max_daily_loss_pct=t.max_daily_loss_pct,
            max_consecutive_losses=t.max_consecutive_losses,
            max_concurrent_open=t.max_concurrent_open,
            cooldown_after_trade_s=t.cooldown_after_trade_s,
        )
        self.executor = Executor(
            client=self.client,
            stake=t.stake,
            currency=t.currency,
            duration_ticks=t.duration_ticks,
            max_price_slippage_pct=t.max_price_slippage_pct,
        )
        self.martingale = MartingaleStaking(
            base_stake=t.stake,
            factor=t.martingale_factor,
            max_steps=t.martingale_max_steps,
            enabled=t.martingale_enabled,
        )
        self.ensemble = Ensemble(
            alpha=t.alpha,
            min_edge=t.min_edge,
            min_edge_sigma_multiple=t.min_edge_sigma_multiple,
            min_models_agreeing=t.min_models_agreeing,
            min_markov_state_count=t.min_markov_state_count,
            ljung_box_lags=t.ljung_box_lags,
            arma_ar_order=t.arma_ar_order,
            arma_ma_order=t.arma_ma_order,
            arma_min_n=t.arma_min_n,
        )

        self.pnl = PnLLedger(starting_balance=100.0)  # overwritten once connect() reports the real balance

        self.buffers: dict[str, RollingDigitBuffer] = {}
        self.markov_layers: dict[str, MarkovLayer] = {}
        self.learners: dict[str, Learner] = {}
        self.pending: dict[str, PendingPrediction | None] = {}
        self._eval_counter: dict[str, int] = {}
        # Deriv sends pip_size with every tick and with ticks_history; cached
        # per symbol so last_digit() always gets the real quoted precision
        # instead of falling back to str(quote).
        self.pip_sizes: dict[str, float] = {}

        for symbol in t.symbols:
            self.buffers[symbol] = RollingDigitBuffer(t.buffer_size)
            self.markov_layers[symbol] = MarkovLayer(orders=tuple(t.markov_orders))
            model_names = ["zscore", "arma"] + [f"markov_order_{o}" for o in t.markov_orders]
            self.learners[symbol] = Learner(
                model_names,
                learning_rate=t.weight_learning_rate,
                calibration_window=t.calibration_window,
                calibration_pause_threshold=t.calibration_pause_threshold,
            )
            self.pending[symbol] = None
            self._eval_counter[symbol] = 0

        self._markov_save_task: asyncio.Task | None = None

    async def start(self) -> None:
        await self.client.connect()
        if self.client.initial_balance:
            self.risk.state.starting_balance = self.client.initial_balance
            self.risk.state.balance = self.client.initial_balance
            self.pnl.starting_balance = self.client.initial_balance
        for symbol in self.settings.trading.symbols:
            await self.client.subscribe_ticks(symbol, self._tick_handler(symbol))
        logger.info("subscribed to: %s", ", ".join(self.settings.trading.symbols))
        asyncio.create_task(self._load_or_seed_all_markov_state(), name="markov_load_seed")

    async def _load_or_seed_all_markov_state(self) -> None:
        for symbol in self.settings.trading.symbols:
            try:
                had_persisted_state = await self._load_markov_state(symbol)
                if not had_persisted_state:
                    await self._seed_markov_state(symbol)
            except Exception:
                logger.exception("%s: markov load/seed failed, continuing without it", symbol)
            await asyncio.sleep(1.0)

    async def _load_markov_state(self, symbol: str) -> bool:
        """Restore cumulative markov counts from Supabase.

        Deliberately uses the SAME `digit_markov_state` table as
        digit_over_bot (same symbol/order_/counts shape) rather than a
        separate table -- the Markov chain here models the raw last-digit
        stream itself, which doesn't depend on which contract type reads
        it. Running this bot on the same symbols/Supabase project as
        digit_over_bot means both benefit from each other's accumulated
        history instead of warming up from zero independently. If you'd
        rather keep them fully isolated, point this bot at a different
        Supabase project (or change the table name below)."""
        rows = await self.store.select("digit_markov_state", {"symbol": symbol})
        if not rows:
            logger.info("%s: no persisted markov state found (fresh start for this symbol)", symbol)
            return False
        state = {row["order_"]: row["counts"] for row in rows}
        self.markov_layers[symbol].import_state(state)
        logger.info("%s: restored markov state for orders %s", symbol, sorted(state.keys()))
        return True

    async def _seed_markov_state(self, symbol: str, history_count: int = 5000) -> None:
        try:
            prices, pip_size = await self.client.ticks_history(symbol, count=history_count)
        except Exception:
            logger.exception("%s: markov seed failed, continuing without it", symbol)
            return
        if pip_size:
            self.pip_sizes[symbol] = pip_size
        markov = self.markov_layers[symbol]
        buffer = self.buffers[symbol]
        for price in prices:
            digit = last_digit(price, self.pip_sizes.get(symbol))
            markov.observe(buffer.window(), digit)
            buffer.push(digit)
        logger.info("%s: seeded markov state from %d historical ticks", symbol, len(prices))

    async def _save_markov_state(self, symbol: str) -> None:
        state = self.markov_layers[symbol].export_state()
        saved_orders = []
        for order, counts in state.items():
            if not counts:
                continue
            await self.store.upsert(
                "digit_markov_state",
                {"symbol": symbol, "order_": order, "counts": counts},
                on_conflict="symbol,order_",
            )
            saved_orders.append(order)
        logger.info(
            "%s: markov save cycle -- wrote orders %s, skipped empty %s",
            symbol, saved_orders, sorted(set(state.keys()) - set(saved_orders)),
        )

    async def _markov_save_loop(self) -> None:
        while True:
            await asyncio.sleep(MARKOV_SAVE_INTERVAL_S)
            for symbol in self.settings.trading.symbols:
                await self._save_markov_state(symbol)

    def _tick_handler(self, symbol: str):
        async def handler(tick: dict[str, Any]) -> None:
            try:
                await self._on_tick(symbol, tick)
            except Exception:  # noqa: BLE001
                logger.exception("%s: unhandled error in _on_tick", symbol)
        return handler

    async def _on_tick(self, symbol: str, tick: dict[str, Any]) -> None:
        quote = tick.get("quote")
        if quote is None:
            return
        pip_size = tick.get("pip_size")
        if pip_size:
            self.pip_sizes[symbol] = pip_size
        digit = last_digit(quote, self.pip_sizes.get(symbol))
        buffer = self.buffers[symbol]
        markov = self.markov_layers[symbol]
        learner = self.learners[symbol]

        # (1) Score the PREVIOUS tick's prediction against the digit that
        # just arrived.
        pending = self.pending.get(symbol)
        if pending is not None:
            outcome_even = digit % 2 == 0
            learner.observe_tick(pending.per_model_p_even, pending.p_fair, outcome_even)
            learner.observe_ensemble(pending.combined_p_even, outcome_even)

        # (2) Update the Markov tables using the state as it was BEFORE this
        # digit, then push the new digit into the rolling window.
        history_before = buffer.window()
        markov.observe(history_before, digit)
        buffer.push(digit)

        # (3) Generate a fresh prediction for the NEXT digit.
        weights = learner.weights_snapshot()
        result = self.ensemble.evaluate(symbol, buffer.window(), markov, weights)

        self._eval_counter[symbol] += 1
        if result.should_trade or self._eval_counter[symbol] % LOG_EVERY_N_EVALUATIONS == 0:
            asyncio.create_task(self._log_evaluation(symbol, result))

        if self.settings.log_every_evaluation or result.should_trade:
            logger.info(describe(result))

        per_model_p_even: dict[str, float | None] = {}
        for v in result.votes:
            per_model_p_even[v.name] = (result.p_fair + v.edge) if (v.available and v.edge is not None) else None
        combined_p_even = (result.p_fair + result.combined_edge) if result.combined_edge is not None else None
        self.pending[symbol] = PendingPrediction(per_model_p_even, result.p_fair, combined_p_even, result)

        # (4) Self-doubt breaker.
        paused, pause_reason = learner.should_pause()
        if paused:
            logger.warning("%s: trading paused -- %s", symbol, pause_reason)
            return

        if not result.should_trade or result.direction is None:
            return

        can_trade, why_not = self.risk.can_trade(symbol)
        if not can_trade:
            logger.info("%s: signal fired but risk manager blocked it: %s", symbol, why_not)
            return

        t = self.settings.trading
        duration_choice = select_duration(
            buffer.window(),
            t.duration_candidates,
            want_even=(result.direction == Direction.EVEN),
            n_samples=t.duration_mc_samples,
            block_size=t.duration_mc_block_size,
        )
        chosen_duration = duration_choice.duration_ticks if duration_choice is not None else None
        if duration_choice is not None:
            logger.info(
                "%s: MC duration select -> %dt (p_win=%.3f) candidates=%s",
                symbol, duration_choice.duration_ticks, duration_choice.win_prob,
                {k: round(v, 3) for k, v in duration_choice.per_candidate.items()},
            )
        else:
            logger.info("%s: MC duration select -> window too short, falling back to DURATION_TICKS", symbol)

        attempt = await self.executor.try_execute(
            result, duration_ticks=chosen_duration, stake=self.martingale.stake_for(symbol)
        )
        if not attempt.executed:
            logger.info("%s: signal fired but did not execute: %s", symbol, attempt.reason)
            return

        if self.martingale.enabled and self.martingale.step_for(symbol) > 0:
            logger.info(
                "%s: martingale step=%d stake=%.2f", symbol, self.martingale.step_for(symbol), attempt.stake or 0.0
            )

        self.risk.record_open(symbol)
        await self.store.insert(
            "digit_evenodd_trades",
            {
                "symbol": symbol,
                "contract_id": attempt.contract_id,
                "direction": attempt.direction.value if attempt.direction else None,
                "stake": attempt.stake,
                "payout": attempt.payout,
                "p_estimate": attempt.conservative_p,
                "combined_edge": result.combined_edge,
                "agreement_count": result.agreement_count,
                "votes_available": result.votes_available,
                "reasons": "; ".join(result.reasons),
                "opened_epoch": tick.get("epoch"),
                "duration_ticks": attempt.duration_ticks,
            },
        )
        await self.client.subscribe_contract(attempt.contract_id, self._settlement_handler(symbol, attempt))

    def _settlement_handler(self, symbol: str, attempt: TradeAttempt):
        contract_id = attempt.contract_id

        async def handler(poc: dict[str, Any]) -> None:
            if not poc.get("is_sold"):
                return
            profit = float(poc.get("profit", 0.0))
            self.risk.record_settlement(symbol, profit)
            self.martingale.record_result(symbol, win=profit > 0)
            self.client.unsubscribe_contract(contract_id)
            await self.store.update(
                "digit_evenodd_trades",
                match={"contract_id": contract_id},
                patch={
                    "profit": profit,
                    "win": profit > 0,
                    "closed_epoch": poc.get("date_expiry") or poc.get("sell_time"),
                },
            )
            logger.info(
                "%s: contract %s settled, profit=%.2f, balance=%.2f",
                symbol, contract_id, profit, self.risk.state.balance,
            )
            self.pnl.record(
                symbol=symbol,
                contract_id=contract_id,
                stake=attempt.stake or 0.0,
                payout=attempt.payout or 0.0,
                profit=profit,
                balance_after=self.risk.state.balance,
            )
            logger.info("P&L\n%s", self.pnl.render())
        return handler

    async def _log_evaluation(self, symbol: str, result: EnsembleResult) -> None:
        markov_edges = {}
        for order, est in result.markov_per_order.items():
            markov_edges[order] = (est.p_even() - result.p_fair) if est is not None else None
        await self.store.insert(
            "digit_evenodd_ensemble_log",
            {
                "symbol": symbol,
                "n": result.n,
                "p_fair": result.p_fair,
                "combined_edge": result.combined_edge,
                "combined_se": result.combined_se,
                "direction": result.direction.value if result.direction else None,
                "agreement_count": result.agreement_count,
                "votes_available": result.votes_available,
                "should_trade": result.should_trade,
                "chi2_stat": result.chi2.chi2_stat if result.chi2 else None,
                "chi2_p": result.chi2.p_value if result.chi2 else None,
                "zscore_z": result.zscore.z if result.zscore else None,
                "zscore_p": result.zscore.p_value if result.zscore else None,
                "markov1_edge": markov_edges.get(1),
                "markov2_edge": markov_edges.get(2),
                "markov3_edge": markov_edges.get(3),
                "ljungbox_q": result.ljung_box.q_stat if result.ljung_box else None,
                "ljungbox_p": result.ljung_box.p_value if result.ljung_box else None,
                "runs_z": result.runs.z if result.runs else None,
                "runs_p": result.runs.p_value if result.runs else None,
                "arma_edge": next((v.edge for v in result.votes if v.name == "arma" and v.available), None),
                "arma_se": next((v.se for v in result.votes if v.name == "arma" and v.available), None),
                "reasons": "; ".join(result.reasons),
            },
        )

    async def run_forever(self) -> None:
        try:
            await self.start()
            self._markov_save_task = asyncio.create_task(self._markov_save_loop())
            while True:
                await asyncio.sleep(3600)
        finally:
            if self._markov_save_task is not None:
                self._markov_save_task.cancel()
            for symbol in self.settings.trading.symbols:
                await self._save_markov_state(symbol)
            await self.client.close()
            await self.store.close()
