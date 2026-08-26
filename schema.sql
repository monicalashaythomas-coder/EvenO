-- Run this once against your Supabase project (SQL editor) before starting the bot.
--
-- digit_markov_state is SHARED with digit_over_bot's schema.sql -- same
-- table, same shape (symbol/order_/counts). It models the raw last-digit
-- stream, which is contract-agnostic, so if you point this bot at the
-- same Supabase project as digit_over_bot, both bots warm up orders 2/3
-- faster by sharing accumulated history. `create table if not exists`
-- below is a no-op if digit_over_bot already created it -- safe to run
-- either way, in either order.

create table if not exists digit_evenodd_trades (
    id bigint generated always as identity primary key,
    symbol text not null,
    contract_id bigint,
    direction text not null,  -- 'EVEN' or 'ODD'
    stake numeric not null,
    payout numeric,
    profit numeric,
    win boolean,
    p_estimate numeric,
    combined_edge numeric,
    agreement_count int,
    votes_available int,
    reasons text,
    opened_epoch bigint,
    closed_epoch bigint,
    created_at timestamptz not null default now()
);

create table if not exists digit_evenodd_ensemble_log (
    id bigint generated always as identity primary key,
    symbol text not null,
    n int,
    p_fair numeric,
    combined_edge numeric,
    combined_se numeric,
    direction text,  -- 'EVEN' or 'ODD', whichever the combined edge favored
    agreement_count int,
    votes_available int,
    should_trade boolean,
    chi2_stat numeric,
    chi2_p numeric,
    zscore_z numeric,
    zscore_p numeric,
    markov1_edge numeric,
    markov2_edge numeric,
    markov3_edge numeric,
    ljungbox_q numeric,
    ljungbox_p numeric,
    runs_z numeric,
    runs_p numeric,
    arma_edge numeric,
    arma_se numeric,
    reasons text,
    created_at timestamptz not null default now()
);

-- Adds the Ljung-Box / runs-test / ARMA columns above if this table was
-- created by an older version of this schema -- safe to run either way.
alter table digit_evenodd_ensemble_log add column if not exists ljungbox_q numeric;
alter table digit_evenodd_ensemble_log add column if not exists ljungbox_p numeric;
alter table digit_evenodd_ensemble_log add column if not exists runs_z numeric;
alter table digit_evenodd_ensemble_log add column if not exists runs_p numeric;
alter table digit_evenodd_ensemble_log add column if not exists arma_edge numeric;
alter table digit_evenodd_ensemble_log add column if not exists arma_se numeric;

create table if not exists digit_markov_state (
    symbol text not null,
    order_ int not null,
    counts jsonb not null,
    updated_at timestamptz not null default now(),
    primary key (symbol, order_)
);

create index if not exists idx_digit_evenodd_trades_symbol on digit_evenodd_trades (symbol, created_at desc);
create index if not exists idx_digit_evenodd_ensemble_log_symbol on digit_evenodd_ensemble_log (symbol, created_at desc);
