begin;
create schema if not exists stock_ml_batch;
revoke all on schema stock_ml_batch from public, anon, authenticated;
create table if not exists stock_ml_batch.control (
    singleton boolean primary key default true check (singleton),
    enabled boolean not null default false,
    stopped_at timestamptz not null default '-infinity'
);
insert into stock_ml_batch.control default values on conflict do nothing;
create table if not exists stock_ml_batch.cycles (
    cycle timestamptz primary key,
    due_at timestamptz,
    dispatch_batch smallint check (dispatch_batch between 1 and 9),
    calibrated_at timestamptz
);
create table if not exists stock_ml_batch.folds (
    cycle timestamptz not null references stock_ml_batch.cycles(cycle),
    stock smallint not null check (stock between 1 and 35),
    fold smallint not null check (fold between 0 and 29),
    results jsonb not null check (jsonb_array_length(results) > 0),
    primary key (cycle, stock, fold)
);
create table if not exists stock_ml_batch.batches (
    cycle timestamptz not null references stock_ml_batch.cycles(cycle),
    batch smallint not null check (batch between 1 and 9),
    run_id text not null,
    completed_at timestamptz not null default now(),
    primary key (cycle, batch)
);
create table if not exists stock_ml_batch.calibrated_stocks (
    cycle timestamptz not null references stock_ml_batch.cycles(cycle),
    stock smallint not null check (stock between 1 and 35),
    applied integer not null check (applied >= 0),
    primary key (cycle, stock)
);
commit;
