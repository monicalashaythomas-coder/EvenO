"""
Central configuration for the digit-even/odd bot.

Same env-driven design as digit_over_bot/src/config.py -- see that file's
docstring. The one structural difference: there is no BARRIER setting.
Even/Odd always splits the digit space exactly in half (5 even, 5 odd), so
p_fair is fixed at 0.5 everywhere rather than depending on a barrier
value, and the bot is bidirectional (trades DIGITEVEN or DIGITODD
depending on which way the ensemble's edge points) rather than
Over-only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [s.strip() for s in raw.split(",") if s.strip()]


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_int_list(name: str, default: str) -> list[int]:
    raw = os.getenv(name, default)
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class DerivConfig:
    app_id: str = field(default_factory=lambda: os.getenv("DERIV_APP_ID", ""))
    api_token: str = field(default_factory=lambda: os.getenv("DERIV_API_TOKEN", ""))
    endpoint: str = field(
        default_factory=lambda: os.getenv("DERIV_WS_ENDPOINT", "wss://ws.derivws.com/websockets/v3")
    )


@dataclass(frozen=True)
class SupabaseConfig:
    url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", ""))
    service_key: str = field(default_factory=lambda: os.getenv("SUPABASE_SERVICE_KEY", ""))
    enabled: bool = field(default_factory=lambda: _env_bool("SUPABASE_ENABLED", True))


@dataclass(frozen=True)
class TradingConfig:
    symbols: list[str] = field(
        default_factory=lambda: _env_list("SYMBOLS", "R_10,R_25,R_50,R_75,R_100")
    )
    # No BARRIER setting -- Even/Odd splits the digit space exactly in
    # half, always, regardless of symbol.
    stake: float = field(default_factory=lambda: _env_float("STAKE", 0.35))
    currency: str = field(default_factory=lambda: os.getenv("CURRENCY", "USD"))
    duration_ticks: int = field(default_factory=lambda: _env_int("DURATION_TICKS", 1))
    max_price_slippage_pct: float = field(default_factory=lambda: _env_float("MAX_PRICE_SLIPPAGE_PCT", 5.0))

    duration_candidates: list[int] = field(default_factory=lambda: _env_int_list("DURATION_CANDIDATES", "1,3,5"))
    duration_mc_samples: int = field(default_factory=lambda: _env_int("DURATION_MC_SAMPLES", 5000))
    duration_mc_block_size: int = field(default_factory=lambda: _env_int("DURATION_MC_BLOCK_SIZE", 10))

    window_sizes: list[int] = field(default_factory=lambda: [100, 250, 500, 1000])
    buffer_size: int = field(default_factory=lambda: _env_int("BUFFER_SIZE", 1000))
    markov_orders: list[int] = field(default_factory=lambda: [1, 2, 3])

    # Statistical gating. See src/ensemble.py for how these combine.
    # MIN_MODELS_AGREEING defaults to 4 here (not 3) -- same tightened
    # value settled on for digit_over_bot after the earlier session showed
    # 3/4-agreement trades running at a realized win rate below breakeven.
    alpha: float = field(default_factory=lambda: _env_float("ALPHA", 0.01))
    min_edge: float = field(default_factory=lambda: _env_float("MIN_EDGE", 0.03))
    min_edge_sigma_multiple: float = field(default_factory=lambda: _env_float("MIN_EDGE_SIGMA_MULTIPLE", 2.0))
    min_models_agreeing: int = field(default_factory=lambda: _env_int("MIN_MODELS_AGREEING", 7))
    min_markov_state_count: int = field(default_factory=lambda: _env_int("MIN_MARKOV_STATE_COUNT", 30))

    # Ljung-Box / runs-test / ARMA layer -- see src/ensemble.py's docstring
    # for how these three fit into the vote/gate split.
    ljung_box_lags: int = field(default_factory=lambda: _env_int("LJUNG_BOX_LAGS", 10))
    arma_ar_order: int = field(default_factory=lambda: _env_int("ARMA_AR_ORDER", 3))
    arma_ma_order: int = field(default_factory=lambda: _env_int("ARMA_MA_ORDER", 1))
    arma_min_n: int = field(default_factory=lambda: _env_int("ARMA_MIN_N", 150))

    # Risk / circuit breakers.
    max_daily_loss_pct: float = field(default_factory=lambda: _env_float("MAX_DAILY_LOSS_PCT", 10.0))
    max_consecutive_losses: int = field(default_factory=lambda: _env_int("MAX_CONSECUTIVE_LOSSES", 6))
    max_concurrent_open: int = field(default_factory=lambda: _env_int("MAX_CONCURRENT_OPEN", 1))
    cooldown_after_trade_s: float = field(default_factory=lambda: _env_float("COOLDOWN_AFTER_TRADE_S", 0.0))

    # Online relearning.
    weight_learning_rate: float = field(default_factory=lambda: _env_float("WEIGHT_LEARNING_RATE", 0.1))
    calibration_window: int = field(default_factory=lambda: _env_int("CALIBRATION_WINDOW", 200))
    calibration_pause_threshold: float = field(
        default_factory=lambda: _env_float("CALIBRATION_PAUSE_THRESHOLD", 0.08)
    )

    # Martingale staking (off by default -- see src/martingale.py).
    martingale_enabled: bool = field(default_factory=lambda: _env_bool("MARTINGALE_ENABLED", False))
    martingale_factor: float = field(default_factory=lambda: _env_float("MARTINGALE_FACTOR", 1.18))
    martingale_max_steps: int = field(default_factory=lambda: _env_int("MARTINGALE_MAX_STEPS", 3))


@dataclass(frozen=True)
class Settings:
    deriv: DerivConfig = field(default_factory=DerivConfig)
    supabase: SupabaseConfig = field(default_factory=SupabaseConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    dry_run: bool = field(default_factory=lambda: _env_bool("DRY_RUN", False))
    log_every_evaluation: bool = field(default_factory=lambda: _env_bool("LOG_EVERY_EVALUATION", True))


SETTINGS = Settings()
