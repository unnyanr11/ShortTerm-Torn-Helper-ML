"""Run with direct/pooler PostgreSQL URLs supplied in environment secrets."""
import argparse
from datetime import datetime, timezone
import json
import os
import sys

from model import VERSION, fit_model, signal


def process(project, dsn, dry_run):
    import psycopg
    from psycopg.types.json import Jsonb
    # Do not log connection strings or raw database errors containing credentials.
    with psycopg.connect(dsn, sslmode='require', connect_timeout=15,
                         autocommit=True) as conn:
        conn.execute("set statement_timeout = '30s'")
        settings = conn.execute('''select project_number, enabled,
            analysis_minutes, horizon_minutes from stock_engine.settings
            where singleton''').fetchone()
        if not settings or settings[0] != project:
            raise ValueError('project number does not match database assignment')
        if not settings[1]:
            print(f'sg{project}: disabled')
            return
        analysis, horizon = settings[2:]
        stocks = conn.execute('select stock_id from stock_engine.stocks').fetchall()
        for (stock,) in stocks:
            if stock not in (project * 2 - 1, project * 2) or stock > 35:
                raise ValueError('unexpected stock assignment')
            # Retrieve exact quarter-hour observations, never filled prices.
            rows = conn.execute('''select observed_at, price
                from stock_engine.prices where stock_id=%s
                and observed_at >= now() - interval '180 days'
                and mod(extract(epoch from observed_at)::bigint,900)=0
                order by observed_at''', (stock,)).fetchall()
            if not rows or (datetime.now(timezone.utc) - rows[-1][0]).total_seconds() > 1200:
                print(f'sg{project} stock {stock}: waiting for fresh observations')
                continue
            times = [int(r[0].timestamp() // 60) for r in rows]
            try:
                result = fit_model(times, [float(r[1]) for r in rows], analysis, horizon)
            except ValueError as exc:
                print(f'sg{project} stock {stock}: {exc}')
                continue
            zone = signal(result)
            print(f'sg{project} stock {stock}: {zone}, validated={result.approved}')
            if dry_run:
                continue
            origin, price = rows[-1][0], float(rows[-1][1])
            target = datetime.fromtimestamp((times[-1] + horizon) * 60, timezone.utc)
            with conn.transaction():
                # Coordinate two workers without holding a transaction during fitting.
                conn.execute('select pg_advisory_xact_lock(%s,%s)', (74182, stock))
                conn.execute('''insert into stock_engine.ml_models
                    (stock_id,strategy,analysis_minutes,horizon_minutes,
                     trained_through,parameters,metrics)
                    values(%s,%s,%s,%s,%s,%s,%s)
                    on conflict(stock_id,strategy,analysis_minutes,horizon_minutes)
                    do update set trained_at=now(),trained_through=excluded.trained_through,
                      parameters=excluded.parameters,metrics=excluded.metrics
                    where stock_engine.ml_models.trained_through <= excluded.trained_through''',
                    (stock, VERSION, analysis, horizon, origin,
                     Jsonb(result.parameters), Jsonb(result.metrics)))
                conn.execute('''insert into stock_engine.ml_forecasts
                    (stock_id,strategy,origin_at,target_at,analysis_minutes,horizon_minutes,
                     origin_price,predicted_price,predicted_return,error_q90,signal,validation)
                    values(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    on conflict do nothing''',
                    (stock, VERSION, origin, target, analysis, horizon, price,
                     price * (1 + result.prediction), result.prediction,
                     result.uncertainty, zone, Jsonb(result.metrics)))
        if not dry_run:
            conn.execute('''update stock_engine.ml_forecasts f
                set actual_price=p.price, checked_at=now(),
                    absolute_return_error=abs(f.predicted_return-(p.price/f.origin_price-1)),
                    direction_correct=case when p.price=f.origin_price then null
                        else sign(f.predicted_return)=sign(p.price-f.origin_price) end
                from stock_engine.prices p where f.checked_at is null
                and f.stock_id=p.stock_id and f.target_at=p.observed_at
                and f.target_at<=now()''')
            conn.execute("delete from stock_engine.ml_forecasts where origin_at < now() - interval '180 days'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    projects = json.loads(os.environ.get('STOCK_ML_PROJECTS_JSON', '{}'))
    if not projects:
        parser.error('Set STOCK_ML_PROJECTS_JSON to a mapping of project numbers to PostgreSQL URLs')
    failed = False
    for number, dsn in projects.items():
        try:
            project = int(number)
            if not 1 <= project <= 18:
                raise ValueError('invalid project number')
            process(project, dsn, args.dry_run)
        except Exception as exc:
            failed = True
            print(f'sg{number}: failed ({type(exc).__name__}); check database setup/connectivity',
                  file=sys.stderr)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
