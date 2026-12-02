-- Run once in each project AFTER the stock_engine collector script.
-- Does not change collection, SQL baseline, holdings, or website routing.
begin;
create table if not exists stock_engine.ml_models (
  stock_id integer not null references stock_engine.stocks(stock_id),
  strategy text not null,
  analysis_minutes integer not null,
  horizon_minutes integer not null,
  trained_at timestamptz not null default now(),
  trained_through timestamptz not null,
  parameters jsonb not null,
  metrics jsonb not null,
  primary key(stock_id, strategy, analysis_minutes, horizon_minutes)
);
create table if not exists stock_engine.ml_forecasts (
  stock_id integer not null references stock_engine.stocks(stock_id),
  strategy text not null,
  origin_at timestamptz not null,
  target_at timestamptz not null,
  issued_at timestamptz not null default now(),
  analysis_minutes integer not null,
  horizon_minutes integer not null,
  origin_price numeric not null check(origin_price > 0),
  predicted_price numeric not null check(predicted_price > 0),
  predicted_return double precision not null,
  error_q90 double precision not null,
  signal text not null check(signal in ('Buy','Sell','Wait')),
  validation jsonb not null,
  actual_price numeric,
  checked_at timestamptz,
  absolute_return_error double precision,
  direction_correct boolean,
  primary key(stock_id,strategy,origin_at,analysis_minutes,horizon_minutes),
  check(target_at > origin_at)
);
create index if not exists stock_ml_pending
  on stock_engine.ml_forecasts(target_at) where checked_at is null;
alter table stock_engine.ml_models enable row level security;
alter table stock_engine.ml_forecasts enable row level security;
revoke all on stock_engine.ml_models, stock_engine.ml_forecasts
  from public, anon, authenticated;
commit;
