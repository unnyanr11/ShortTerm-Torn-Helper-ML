"""Durable short-term walk-forward evaluation and calibration for virtual stocks."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from multiprocessing import get_context
import os
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from psycopg.types.json import Jsonb

from actions_runner import cache_load, cache_output, cache_save, stock_assignments
from diagnostics import safe_error
from realtime_model import SHORT_HORIZONS, SHORT_RANGES, baseline_forecast, calibrate, feature_matrix, infer, prepare_series, train_range
from realtime_store import connect, read_prices, save_payloads

FOLDS = 30
DAY_MINUTES = 1440
UTC = timezone.utc


def batch_stocks(batch):
    return range((batch - 1) * 4 + 1, min(batch * 4, 35) + 1)


def cycle_at(value):
    value = value.astimezone(UTC)
    return value.replace(hour=value.hour // 6 * 6, minute=0, second=0, microsecond=0)


def coordinator():
    return connect(os.environ["STOCK_ML_COORDINATOR_DSN"])


def ensure_running(conn, cycle):
    row = conn.execute(
        "select enabled and %s >= stopped_at from stock_ml_batch.control where singleton",
        (cycle,),
    ).fetchone()
    if not row or not row[0]:
        raise RuntimeError("Short-term work is stopped or the cycle was cancelled")


def evaluate_fold(times, prices, origin):
    # Freeze both training features and labels strictly before the forecast origin.
    # The trainer already caps candidate rows and purges its own temporal splits.
    end = np.searchsorted(times, origin)
    point = np.searchsorted(times, origin)
    if point == len(times) or times[point] != origin:
        return []
    train_times, train_prices = times[:end], prices[:end]
    prepared_training = prepare_series(train_times, train_prices) if end else None
    prepared_origin = prepare_series(times[:point + 1], prices[:point + 1])
    results = []
    for window in SHORT_RANGES:
        features, valid = feature_matrix(times[:point + 1], prices[:point + 1],
                                         [origin], window, prepared_origin)
        models = train_range(train_times, train_prices, "short", window,
                             SHORT_HORIZONS, prepared_training) if end and valid[0] else {}
        for horizon in SHORT_HORIZONS:
            model = models.get(horizon, {})
            target = np.searchsorted(times, origin + horizon)
            if target == len(times) or times[target] != origin + horizon:
                continue
            actual = float(prices[target] / prices[point] - 1)
            left = np.searchsorted(times, origin - window, side="right")
            trend = baseline_forecast(times[left:point + 1], prices[left:point + 1],
                                      origin, window, horizon)
            if trend["status"] == "ready":
                results.append(dict(method="trend", window=window, horizon=horizon, origin=int(origin),
                                    raw=trend["raw_return"], actual=actual))
            if model.get("status") != "ready":
                continue
            raw = float(infer(model["parameters"], features[0]))
            if not np.isfinite(raw) or not np.isfinite(actual):
                continue
            expected_net = (1 + raw) * .999 - 1
            actual_net = (1 + actual) * .999 - 1
            results.append({"absolute_error": abs(raw - actual),
                            "squared_error": (raw - actual) ** 2,
                            "direction_correct": bool(np.sign(raw) == np.sign(actual)),
                            "expected_net": expected_net, "actual_net": actual_net,
                            "false_buy": expected_net >= .001 and actual_net < .001,
                            "false_sell": raw < 0 and actual >= 0,
                            "window": window, "horizon": horizon, "origin": int(origin),
                            "raw": raw, "actual": actual, "model": model["model_id"],
                            "origin_price": float(prices[point]), "actual_price": float(prices[target])})
    return results


def backtest_stock(task):
    stock, project, dsn, cycle = task
    try:
        with coordinator() as registry, connect(dsn) as shard:
            if not registry.execute("select pg_try_advisory_lock(743021, %s)", (stock,)).fetchone()[0]:
                raise RuntimeError("Stock backtest is already running")
            assignment = shard.execute("select project_number, enabled from stock_engine.settings where singleton").fetchone()
            if assignment != (project, True):
                raise RuntimeError("Stock project is unavailable")
            ensure_running(registry, cycle)
            completed = {row[0] for row in registry.execute(
                "select fold from stock_ml_batch.folds where cycle=%s and stock=%s",
                (cycle, stock)).fetchall()}
            if len(completed) == FOLDS:
                return True
            if abs((datetime.now(UTC) - cycle).total_seconds()) < 23 * 3600:
                # A day of headroom covers cycle boundaries and recent retries.
                old, watermark = cache_load(project, stock)
                (times, prices), watermark = read_prices(
                    shard, stock, old, watermark, history_minutes=181 * DAY_MINUTES
                )
                if len(times):
                    cache_save(project, stock, (times, prices), watermark)
                cycle_minute = int(cycle.timestamp() // 60)
                inside = (times > cycle_minute - 180 * DAY_MINUTES) & (times <= cycle_minute)
                times, prices = times[inside], prices[inside]
            else:
                # Historical retries may need observations outside the rolling cache.
                rows = shard.execute("""select extract(epoch from observed_at)::bigint / 60, price
                    from stock_engine.prices where stock_id=%s
                    and observed_at > %s - interval '180 days' and observed_at <= %s
                    order by observed_at""", (stock, cycle, cycle)).fetchall()
                times = np.asarray([row[0] for row in rows], dtype=np.int64)
                prices = np.asarray([row[1] for row in rows], dtype=float)
            latest = int(cycle.timestamp() // 60) - DAY_MINUTES
            for fold in range(FOLDS):
                ensure_running(registry, cycle)
                if fold in completed:
                    continue
                origin = latest - (FOLDS - 1 - fold) * DAY_MINUTES
                results = evaluate_fold(times, prices, origin)
                if not results:
                    # A missing historical origin is a completed scan with no usable samples.
                    results = [{"method": "missing"}]
                registry.execute("""insert into stock_ml_batch.folds values (%s,%s,%s,%s)
                    on conflict do nothing""", (cycle, stock, fold, Jsonb(results)))
                print(f"stock={stock} fold={fold + 1}/{FOLDS} results={len(results)}", flush=True)
        return True
    except Exception as exc:
        print(json.dumps({"stock": stock, **safe_error(exc, "backtest")}), flush=True)
        return False


def finish_batch(conn, cycle, batch):
    with conn.transaction():
        ensure_running(conn, cycle)
        conn.execute("select cycle from stock_ml_batch.cycles where cycle=%s for update", (cycle,))
        stock_ids = list(batch_stocks(batch))
        saved = conn.execute("""select count(*) from stock_ml_batch.folds
            where cycle=%s and stock=any(%s)""", (cycle, stock_ids)).fetchone()[0]
        if saved != len(stock_ids) * FOLDS:
            raise RuntimeError("Batch has missing durable folds")
        existing = conn.execute("select count(*) from stock_ml_batch.batches where cycle=%s",
                                (cycle,)).fetchone()[0]
        result = conn.execute("""insert into stock_ml_batch.batches (cycle,batch,run_id)
            values (%s,%s,%s) on conflict do nothing""",
            (cycle, batch, os.getenv("GITHUB_RUN_ID", "local")))
        if existing == 8 and result.rowcount == 1:
            conn.execute("""update stock_ml_batch.cycles set due_at=clock_timestamp()+interval '60 seconds',
                dispatch_batch=%s where cycle=%s and due_at is null""", (batch, cycle))
        return conn.execute("""select dispatch_batch=%s and calibrated_at is null
            from stock_ml_batch.cycles where cycle=%s""", (batch, cycle)).fetchone()[0] is True


def run_calibration(conn, cycle, config):
    if not conn.execute("select pg_try_advisory_lock(743022, 0)").fetchone()[0]:
        raise RuntimeError("Calibration is already running. Retry after that job completes")
    ensure_running(conn, cycle)
    if conn.execute("""select 1 from stock_ml_batch.calibrated_stocks
            where cycle>%s limit 1""", (cycle,)).fetchone():
        raise RuntimeError("A newer cycle has already published calibration")
    record = conn.execute("""select due_at, calibrated_at from stock_ml_batch.cycles
        where cycle=%s""", (cycle,)).fetchone()
    if not record or record[0] is None:
        raise RuntimeError("All nine batches must complete before calibration")
    if record[1] is not None:
        print("This cycle is already calibrated")
        return
    while datetime.now(UTC) < record[0]:
        ensure_running(conn, cycle)
        time.sleep(min(2, max(0, (record[0] - datetime.now(UTC)).total_seconds())))
    for stock, project, dsn in stock_assignments(1, 35, config):
        ensure_running(conn, cycle)
        if conn.execute("select 1 from stock_ml_batch.calibrated_stocks where cycle=%s and stock=%s",
                        (cycle, stock)).fetchone():
            continue
        groups = defaultdict(list)
        trends = defaultdict(list)
        for (rows,) in conn.execute("""select results from stock_ml_batch.folds
                where cycle=%s and stock=%s order by fold""", (cycle, stock)):
            for row in rows:
                if row.get("method") == "missing":
                    continue
                history = trends if row.get("method") == "trend" else groups
                history[stock, "short", row["window"], row["horizon"]].append((row["raw"], row["actual"]))
        keys = [(stock, "short", window, horizon) for window in SHORT_RANGES for horizon in SHORT_HORIZONS]
        candidates = {key: {**calibrate(groups[key]), "trend": calibrate(trends[key])} for key in keys}
        approved = sum(result["active"] for result in candidates.values())
        trend_approved = sum(result["trend"]["active"] for result in candidates.values())
        if candidates:
            with connect(dsn) as shard, shard.transaction():
                assignment = shard.execute("select project_number, enabled from stock_engine.settings where singleton").fetchone()
                if assignment != (project, True):
                    raise RuntimeError("Calibration stock assignment mismatch")
                save_payloads(shard, "calibration", candidates)
                shard.execute("update stock_engine.ml_v2_health set last_calibration=now() where singleton")
        conn.execute("insert into stock_ml_batch.calibrated_stocks values (%s,%s,%s)",
                     (cycle, stock, approved))
        print(f"stock={stock} accepted={approved} trend_accepted={trend_approved} evaluated={len(candidates)}", flush=True)
    conn.execute("update stock_ml_batch.cycles set calibrated_at=now() where cycle=%s", (cycle,))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("backtest", "calibrate", "start", "stop", "status"))
    parser.add_argument("--batch", type=int, choices=range(1, 10))
    parser.add_argument("--cycle", default="")
    parser.add_argument("--exact-cycle", action="store_true")
    args = parser.parse_args()
    try:
        with coordinator() as conn:
            if args.action in ("start", "stop"):
                conn.execute("""update stock_ml_batch.control set enabled=%s,
                    stopped_at=case when %s then stopped_at else now() end where singleton""",
                             (args.action == "start", args.action == "start"))
                if args.action == "start" and (output := os.getenv("GITHUB_OUTPUT")):
                    cycle = conn.execute("select clock_timestamp()").fetchone()[0]
                    with open(output, "a") as file:
                        file.write(f"cycle={cycle.isoformat()}\n")
                return
            if args.action == "status":
                if not conn.execute("select enabled from stock_ml_batch.control where singleton").fetchone()[0]:
                    raise RuntimeError("Short-term ML is stopped")
                return
            config = json.loads(os.environ["STOCK_ML_PROJECTS_JSON"])
            anchor = datetime.fromisoformat(args.cycle) if args.cycle else datetime.now(UTC)
            cycle = anchor.astimezone(UTC) if args.exact_cycle or args.action == "calibrate" else cycle_at(anchor)
            if args.action == "calibrate":
                run_calibration(conn, cycle, config)
                return
            if args.batch is None:
                parser.error("--batch is required for backtesting")
            ensure_running(conn, cycle)
            conn.execute("insert into stock_ml_batch.cycles(cycle) values (%s) on conflict do nothing", (cycle,))
            ids = batch_stocks(args.batch)
            assignments = stock_assignments(ids.start, ids.stop - 1, config)
            with ProcessPoolExecutor(max_workers=len(ids), mp_context=get_context("spawn")) as pool:
                results = list(pool.map(backtest_stock, [(*entry, cycle) for entry in assignments]))
            cache_output()
            if not all(results):
                raise RuntimeError("Stock backtest failed. Retry this batch and cycle")
            due = finish_batch(conn, cycle, args.batch)
            output = os.getenv("GITHUB_OUTPUT")
            if output:
                with open(output, "a") as file:
                    file.write(f"calibrate={str(due).lower()}\ncycle={cycle.isoformat()}\n")
    except Exception as exc:
        print(json.dumps(safe_error(exc, "short_term_cycle")), flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
