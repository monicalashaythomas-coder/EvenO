# digit-evenodd-bot

A standalone Deriv bot that trades **Digit Even/Odd** contracts across
multiple volatility index symbols in parallel. Same statistically-
disciplined ensemble architecture as its sibling, `digit_over_bot`
(z-score + Markov orders 1-3 combined by inverse-variance weighting,
chi-square as a direction-only gate, live EV check against actual quoted
payout, a calibration circuit breaker, per-symbol martingale staking
available but off by default) -- see that repo's README for the full
rationale behind each piece; it isn't repeated here.

## What's actually different from digit_over_bot

Even/Odd splits the digit space exactly in half (5 even digits, 5 odd),
which changes two things structurally, not just cosmetically:

1. **No barrier.** `p_fair` is fixed at 0.5 everywhere. There's no
   `BARRIER` env var, and no dependency on which value it's set to.
2. **Bidirectional.** digit_over_bot only ever trades Over and skips when
   the edge points the other way. Even/Odd has no such asymmetry -- a
   combined edge favoring Even fires `DIGITEVEN`, one favoring Odd fires
   `DIGITODD`. Both directions are live from the start.

Also: `DIGITEVEN`/`DIGITODD` proposals take no `barrier` field at all
(confirmed against `developers.deriv.com`), so `deriv_client.py`'s
`proposal()` here makes barrier optional and omits it entirely rather than
sending a meaningless value.

`MIN_MODELS_AGREEING` defaults to 4 here (not 3) -- carried over from what
digit_over_bot's live session showed: 3/4-agreement trades ran at a
realized win rate below breakeven, and requiring full agreement among
currently-available models was the fix.

## Shared Supabase state

`digit_markov_state` (cumulative Markov counts per symbol/order) uses the
exact same table as digit_over_bot. The Markov layer here models the raw
last-digit stream, which doesn't care which contract type reads it -- so
if this bot points at the same Supabase project as digit_over_bot on the
same symbols, both warm up orders 2/3 faster by sharing history instead of
starting from zero independently. `digit_evenodd_trades` and
`digit_evenodd_ensemble_log` are separate tables (different columns --
`direction` instead of `barrier`), so the two bots' trade/ensemble logs
never collide.

## Setup

Same as digit_over_bot:

1. Deriv app + demo API token from <https://developers.deriv.com>.
2. Run `schema.sql` in your Supabase project's SQL editor (safe to run
   even if digit_over_bot's `schema.sql` already ran against the same
   project -- `create table if not exists` throughout).
3. Fill in `DERIV_APP_ID`, `DERIV_API_TOKEN`, `SUPABASE_URL`,
   `SUPABASE_SERVICE_KEY` as env vars.
4. `pip install -r requirements.txt`
5. `python -m pytest tests/ -q && python -m tests.smoke_test`
6. `python -m src.main`

## Deploying to Railway

Deploy as its own service (`Procfile` / `railway.json` included, same
`worker: python -m src.main` as digit_over_bot) -- don't run this inside
the same Railway service as digit_over_bot, since they're separate
processes with separate env vars, even though they can share a Supabase
project.

## Key config knobs

Same list as digit_over_bot's README, minus `BARRIER` (doesn't exist
here).
