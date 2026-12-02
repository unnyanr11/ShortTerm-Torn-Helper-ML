"""Bounded GitHub Actions job. Python owns all fitting, calibration and inference."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import numpy as np
from realtime_model import (COMBINATIONS,SHORT_RANGES,LONG_RANGES,SHORT_HORIZONS,
    LONG_HORIZONS,prepare_series,feature_matrix,train_range,make_result,baseline_forecast,apply_trend_calibration,calibrate,validate_series)
from diagnostics import safe_error,project_connection,ConnectionStageError
from realtime_store import connect,load_payloads,save_payloads,save_results,read_prices,check_outcomes,health

CACHE = Path(os.environ.get('STOCK_ML_PRICE_CACHE','.stock-ml-price-cache'))


def cache_load(project, stock):
    try:
        with np.load(CACHE/f'{project}-{stock}.npz',allow_pickle=False) as data:
            times,prices=validate_series(data['times'],data['prices'])
            stamp=datetime.fromisoformat(str(data['watermark'].item()))
            if stamp.tzinfo is None or stamp.timestamp()>time.time()+60 or (datetime.now(timezone.utc)-stamp).total_seconds()>7*86400:
                raise ValueError('Expired cache')
            if int(data['project'])!=project or int(data['stock'])!=stock or len(times)>181*1440+2:
                raise ValueError('Invalid cache')
            if times[-1] > time.time()/60+1:
                raise ValueError('Future cache')
            return (times,prices),stamp
    except (OSError,ValueError,KeyError,EOFError):
        return (np.array([],dtype=np.int64),np.array([],dtype=float)),None


def cache_save(project,stock,prices,watermark):
    CACHE.mkdir(parents=True,exist_ok=True)
    # Public market prices only. Never cache credentials, models or user data.
    temporary=CACHE/f'{project}-{stock}.tmp.npz'
    np.savez_compressed(temporary,times=prices[0],prices=prices[1],
        watermark=watermark.isoformat(),project=project,stock=stock)
    temporary.replace(CACHE/f'{project}-{stock}.npz')


def is_due(previous, seconds, now=None):
    return previous is None or ((now or datetime.now(timezone.utc))-previous).total_seconds()>=seconds


def load_backtest_evidence(dsn, stocks):
    with connect(dsn) as conn:
        rows = conn.execute("""select f.stock, f.results from stock_ml_batch.folds f
            where f.stock=any(%s) and f.cycle=(
                select c.cycle from stock_ml_batch.cycles c
                where c.due_at is not null and c.cycle >=
                    (select stopped_at from stock_ml_batch.control where singleton)
                order by c.cycle desc limit 1
            ) order by f.fold""", (stocks,)).fetchall()
    groups = {}
    for stock, results in rows:
        for row in results:
            if "model" in row:
                groups.setdefault(stock, {}).setdefault((row["window"], row["horizon"]), []).append(row)
    return groups


def apply_backtest_evidence(model, rows):
    if model["status"] != "ready":
        return
    metrics = model["metrics"]
    metrics["backtest_samples"] = len(rows)
    if len(rows) < 20:
        return
    mae = float(np.mean([abs(row["raw"] - row["actual"]) for row in rows]))
    baseline = float(np.mean([abs(row["actual"]) for row in rows]))
    metrics.update(backtest_mae=mae, backtest_baseline_mae=baseline,
                   approved=bool(metrics["approved"] and mae < baseline))


def process(project,dsn,force_train=False,force_calibrate=False, *, mode='combined', stock_id=None, backtests=None):
    with project_connection(connect,dsn) as conn:
        lock_key = (74183000, project) if stock_id is None else (74183001 if mode == 'predict' else 74183002, stock_id)
        if not conn.execute('select pg_try_advisory_lock(%s,%s)',lock_key).fetchone()[0]:
            raise ValueError('Another worker owns the project lease')
        assignment=conn.execute('select project_number,enabled from stock_engine.settings where singleton').fetchone()
        if not assignment or assignment[0]!=project:
            raise ValueError('Project assignment mismatch')
        if not assignment[1]:
            print(json.dumps(dict(event='disabled',project=project)),flush=True)
            return
        state=conn.execute('select last_training,last_calibration from stock_engine.ml_v2_health where singleton').fetchone()
        if state is None:
            raise ValueError('Install realtime_setup.sql first')
        train_due=mode=='train' or (mode=='combined' and (force_train or is_due(state[0],600)))
        calibrate_due=mode=='combined' and (force_calibrate or is_due(state[1],10800))
        models={} if mode == 'train' else load_payloads(conn,'models',stock_id=stock_id)
        corrections={} if mode == 'train' else load_payloads(conn,'calibration',stock_id=stock_id)
        stocks=[r[0] for r in conn.execute('select stock_id from stock_engine.stocks order by stock_id').fetchall()]
        if not stocks or any(s not in (project*2-1,project*2) or s>35 for s in stocks):
            raise ValueError('Invalid stock assignment')
        if stock_id is not None:
            if stock_id not in stocks:
                raise ValueError('Stock is missing from its assigned project')
            stocks = [stock_id]
        # Turn off the legacy SQL baseline in this stock project.
        if mode == 'combined':
            conn.execute("select cron.unschedule(jobid) from cron.job where jobname='stock-engine-analysis'")
            conn.execute('select stock_engine.collect_responses()')
            check_outcomes(conn)
        if calibrate_due:
            checks=conn.execute('''select stock_id,style,analysis_minutes,horizon_minutes,raw_return,actual_return
                from stock_engine.ml_v2_checks where checked_at is not null and target_at<=now()
                and origin_at>=now()-interval '180 days' order by target_at''').fetchall()
            groups={}
            for row in checks:
                groups.setdefault(tuple(row[:4]),[]).append(tuple(row[4:]))
            corrections={key:calibrate(groups.get(key,[])[-200:])
                         for stock in stocks for key in [(stock,*combo) for combo in COMBINATIONS]}
            save_payloads(conn,'calibration',corrections)
            conn.execute('update stock_engine.ml_v2_health set last_calibration=now() where singleton')
            conn.execute("delete from stock_engine.ml_v2_checks where origin_at<now()-interval '180 days'")
        backtests = backtests or {}
        started=time.monotonic()
        results={}
        for stock in stocks:
            old,watermark=cache_load(project,stock)
            # Keep a day of headroom for the longest prediction window.
            history_minutes = max(SHORT_RANGES) + 1440 if mode == 'predict' else 259200
            (times,values),watermark=read_prices(conn,stock,old,watermark,history_minutes=history_minutes)
            cache_save(project,stock,(times,values),watermark)
            if not len(times):
                continue
            prepared=prepare_series(times,values)
            if train_due:
                for style,ranges,horizons in [('short',SHORT_RANGES,SHORT_HORIZONS),('long',LONG_RANGES,LONG_HORIZONS)]:
                    if mode == 'train' and style != 'short':
                        continue
                    for window in ranges:
                        fitted=train_range(times,values,style,window,horizons,prepared)
                        for horizon, model in fitted.items():
                            if mode == 'train':
                                apply_backtest_evidence(model, backtests.get((window, horizon), ()))
                            model.setdefault('trained_through',int(times[-1]))
                        mapping={(stock,style,window,h):m for h,m in fitted.items()}
                        save_payloads(conn,'models',mapping)
                        models.update(mapping)
            if mode == 'train':
                continue
            origin=int(times[-1])
            if time.time()/60-origin>3:
                print(json.dumps(dict(event='stale_prices',project=project,stock=stock)),flush=True)
                continue
            features={}
            for style,window,horizon in COMBINATIONS:
                if mode == 'predict' and style != 'short':
                    continue
                if window not in features:
                    x,valid=feature_matrix(times,values,[origin],window,prepared)
                    features[window]=(x[0],bool(valid[0]))
                x,valid=features[window]
                key=(stock,style,window,horizon)
                model=models.get(key)
                if model and model.get('status')=='ready' and origin-model.get('trained_through',0)>60:
                    model=dict(status='training',reason='Waiting for a recently trained Python model')
                result=make_result(model,corrections.get(key),x,valid)
                if mode == 'predict' and result['status'] in ('training', 'insufficient_history'):
                    trend = baseline_forecast(times, values, origin, window, horizon)
                    if trend['status'] == 'ready':
                        trend['training_status'] = result['status']
                        trend['training_reason'] = result['reason']
                        result = apply_trend_calibration(trend, (corrections.get(key) or {}).get('trend'))
                result.update(stock_id=stock,style=style,analysis_minutes=window,horizon_minutes=horizon,
                    origin_minute=origin,origin_price=float(values[-1]),computed_at=time.time(),
                    max_age_minutes=15,prediction_engine='python',execution_mode='github-actions')
                if result['status']=='ready':
                    result['predicted_price']=float(values[-1])*(1+result['predicted_return'])
                    result['lower_price']=max(.000001,float(values[-1])*(1+result['predicted_return']-result['error_q90']))
                    result['upper_price']=float(values[-1])*(1+result['predicted_return']+result['error_q90'])
                results[key]=result
        if results:
            save_results(conn,results)
        if train_due:
            conn.execute('update stock_engine.ml_v2_health set last_training=now(),training_ms=%s where singleton',
                ((time.monotonic()-started)*1000,))
        elapsed=time.monotonic()-started
        if mode != 'train':
            health(conn,elapsed,sum(r['status']=='ready' for r in results.values()),0.)
        statuses = Counter(r['status'] for r in results.values())
        trends = sum(bool(r.get('forecast_method')) for r in results.values())
        print(json.dumps(dict(event='actions_cycle',project=project,stock=stock_id,
            trained=train_due,calibrated=calibrate_due,backtest_combinations=len(backtests),combinations=len(results),
            ready=statuses['ready'],ml_ready=statuses['ready']-trends,trend_ready=trends,
            statuses=dict(statuses),seconds=round(elapsed,3))),flush=True)


def cache_output():
    """Save the public-price cache at most hourly to bound storage churn."""
    marker=CACHE/'cache-saved-at.txt'
    try:
        previous=float(marker.read_text())
    except (OSError,ValueError):
        previous=0.
    due=time.time()-previous>=3600 and any(CACHE.glob('*.npz'))
    if due:
        marker.write_text(str(time.time()))
    output=os.environ.get('GITHUB_OUTPUT')
    if output:
        with open(output,'a') as file:
            file.write(f'cache_save={str(due).lower()}\n')


def stock_assignments(first, last, config):
    if not 1 <= first <= last <= 35:
        raise ValueError('Stock range must be inside 1–35')
    assignments = []
    for stock in range(first, last + 1):
        project = (stock + 1) // 2
        dsn = config.get(str(project))
        if not isinstance(dsn, str) or not dsn:
            raise ValueError(f'Missing connection for project {project}')
        assignments.append((stock, project, dsn))
    return assignments


def run_stock(task):
    stock, project, dsn, mode, backtests = task
    try:
        process(project, dsn, mode=mode, stock_id=stock, backtests=backtests)
        return True
    except Exception as exc:
        original = exc.original if isinstance(exc, ConnectionStageError) else exc
        print(json.dumps(dict(event='stock_failed', stock=stock, project=project,
            error=type(original).__name__, **safe_error(original, 'connect' if isinstance(exc, ConnectionStageError) else 'database_work'))), flush=True)
        return False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--force-train',action='store_true',default=os.getenv('ML_FORCE_TRAIN')=='true')
    parser.add_argument('--force-calibrate',action='store_true',default=os.getenv('ML_FORCE_CALIBRATE')=='true')
    parser.add_argument('--mode', choices=('combined', 'predict', 'train'), default='combined')
    parser.add_argument('--first-stock', type=int, default=1)
    parser.add_argument('--last-stock', type=int, default=35)
    args=parser.parse_args()
    try:
        config=json.loads(os.environ.get('STOCK_ML_PROJECTS_JSON','{}'))
        if not config or any(not 1<=int(n)<=18 for n in config):
            raise ValueError()
    except (ValueError,TypeError):
        parser.error('Set STOCK_ML_PROJECTS_JSON to a mapping of project numbers to PostgreSQL URLs')
    if args.mode != 'combined':
        try:
            assignments = stock_assignments(args.first_stock, args.last_stock, config)
        except ValueError as exc:
            parser.error(str(exc))
        evidence = {}
        if args.mode == 'train' and (dsn := os.getenv('STOCK_ML_COORDINATOR_DSN')):
            try:
                evidence = load_backtest_evidence(dsn, [stock for stock, _, _ in assignments])
            except Exception as exc:
                print(json.dumps(safe_error(exc, 'training_coordinator')), flush=True)
                return 1
        workers = len(assignments)
        if args.mode == 'train':
            available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
            workers = min(workers, available)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as executor:
            results = list(executor.map(run_stock, [(*assignment, args.mode, evidence.get(assignment[0])) for assignment in assignments]))
        cache_output()
        return int(not all(results))
    failed=False
    def execute(entry):
        number,dsn=entry
        try:
            process(int(number),dsn,args.force_train,args.force_calibrate)
            return True
        except Exception as exc:
            # Do not log raw exception text: connection errors can contain passwords.
            original=exc.original if isinstance(exc,ConnectionStageError) else exc
            details=safe_error(original,'connect' if isinstance(exc,ConnectionStageError) else 'database_work')
            print(json.dumps(dict(event='project_failed',project=int(number),error=type(original).__name__,**details)),flush=True)
            return False
    with ThreadPoolExecutor(max_workers=4) as executor:
        failed=not all(list(executor.map(execute,config.items())))
    cache_output()
    return int(failed)


if __name__=='__main__':
    sys.exit(main())
