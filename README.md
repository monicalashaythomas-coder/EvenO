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

## Intelligence layer: Ljung-Box, ARMA, and the runs test

On top of chi-square / z-score / Markov orders 1-3, three more model layers
now feed the ensemble (`src/ensemble.py`):

- **Ljung-Box** (`src/stats/ljung_box.py`) -- tests for joint
  autocorrelation across several lags at once (`LJUNG_BOX_LAGS`, default
  10), instead of eyeballing one lag at a time. A GATE, like chi-square:
  it flags whether serial structure exists and which lag is carrying the
  most of it, but doesn't produce its own probability estimate.
- **Runs test** (`src/stats/runs_test.py`) -- Wald-Wolfowitz test on
  same-parity streak lengths. Also a GATE: fewer runs than chance means
  momentum (bet the last digit's parity repeats), more runs than chance
  means alternation (bet it flips).
- **ARMA** (`src/stats/arma.py`) -- an actual autoregressive /
  moving-average forecaster on the parity series, turned into a real
  edge/se and combined into the same inverse-variance ensemble as zscore
  and Markov (`ARMA_AR_ORDER`=3, `ARMA_MA_ORDER`=1, `ARMA_MIN_N`=150 by
  default; set `ARMA_MA_ORDER=0` for pure AR). Fit via Yule-Walker
  (AR-only) or the two-stage Hannan-Rissanen procedure (when
  `ARMA_MA_ORDER>0`) rather than iterative MLE, specifically so it's cheap
  enough to refit from scratch on the whole window every tick, the same
  way chi-square/z-score/Markov already are -- benchmarked at ~6ms per
  full evaluation on a 1000-digit window, negligible next to Deriv's tick
  cadence.

Ljung-Box and the runs test slot into `agreement_count`/`votes_available`
exactly where chi-square already did (a gate only counts as agreement when
it's significant AND points the same way the combined edge does). ARMA
slots in next to zscore as a genuine `ModelVote`, learned and reweighted by
`src/learner.py` like every other quantitative model.

**`MIN_MODELS_AGREEING` was retuned, not left alone, because the pool it's
checked against got bigger.** `votes_available` is a live count of however
many models/gates actually returned a result that tick, capped by how many
exist at all. Before this layer: zscore + markov(1,2,3) + chi2 = 5 possible
slots, and `MIN_MODELS_AGREEING=4` meant "80% of everything must agree."
After adding arma + ljung_box + runs, the ceiling is 8 slots (zscore, arma,
markov×3, chi2, ljung_box, runs) -- leaving the threshold at 4 would have
quietly dropped the bar to 50% agreement instead of 80%, without anyone
choosing that. The default is now `6` (75%, the closest whole count to the
original ratio) specifically to hold the bar roughly where it was rather
than silently loosening it. Retune from there against a backtest, not by
assuming 6 is the right number for a bidirectional Even/Odd stream -- it's
a preserved-ratio starting point, not a validated one.

`describe()`'s log line now also prints `lb=...` and `runs=...` alongside
the existing `chi2=...`, and `digit_evenodd_ensemble_log` has matching
`ljungbox_q`, `ljungbox_p`, `runs_z`, `runs_p`, `arma_edge`, `arma_se`
columns (added via `alter table ... add column if not exists`, so
re-running `schema.sql` against an existing project is safe).
