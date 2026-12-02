"""Always-on service: minute inference, 10-minute retraining, 3-hour calibration."""
import os
# Keep BLAS from spawning a thread for every core for every tiny Ridge fit.
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import signal
import threading
import time
from urllib.parse import parse_qs, urlparse
import numpy as np
from realtime_model import (COMBINATIONS, SHORT_RANGES, LONG_RANGES, SHORT_HORIZONS,
                            LONG_HORIZONS, feature_matrix, prepare_series, train_range, calibrate, make_result, baseline_forecast)
from realtime_store import (connect, load_payloads, read_prices, save_payloads,
                            save_results, check_outcomes, health)

STOP = threading.Event()


class Project:
    def __init__(self, number, dsn):
        self.number, self.dsn = number, dsn
        self.lock = threading.RLock()
        self.prices, self.models, self.calibration, self.latest = {}, {}, {}, {}
        self.owner = False
        self.next_train = self.next_calibration = 0.
        self.training = self.calibrating = False

    def snapshot(self):
        with self.lock:
            return dict(self.prices), dict(self.models), dict(self.calibration)

    def infer(self, conn, changed):
        start = time.monotonic()
        prices, models, calibration = self.snapshot()
        mapping = {}
        for stock in changed:
            times, values = prices[stock]
            if not len(times):
                continue
            origin = int(times[-1])
            if time.time()/60 - origin > 3:
                continue
            features = {}
            prepared = prepare_series(times, values)
            for style, window, horizon in COMBINATIONS:
                if window not in features:
                    x, valid = feature_matrix(times, values, [origin], window, prepared)
                    features[window] = x[0], bool(valid[0])
                x, valid = features[window]
                key = stock, style, window, horizon
                model = models.get(key)
                if model and model.get('status')=='ready' and origin-model.get('trained_through',0)>60:
                    model = dict(status='training',reason='Waiting for a recently trained model')
                result = make_result(model, calibration.get(key), x, valid)
                if result['status'] != 'ready':
                    result = baseline_forecast(times, values, origin, window, horizon)
                result.update(stock_id=stock, style=style, analysis_minutes=window,
                              horizon_minutes=horizon, origin_minute=origin,
                              origin_price=float(values[-1]), computed_at=time.time())
                if result['status'] == 'ready':
                    result['predicted_price'] = float(values[-1]) * (1+result['predicted_return'])
                mapping[key] = result
        if mapping:
            save_results(conn, mapping)
            with self.lock:
                self.latest.update(mapping)
        elapsed = time.monotonic()-start
        fresh = sum(v['status']=='ready' for v in mapping.values())
        received = conn.execute('''select max(received_at) from stock_engine.prices
            where observed_at=%s''',(datetime.fromtimestamp(max(v['origin_minute'] for v in mapping.values())*60,timezone.utc),)).fetchone()[0] if mapping else None
        arrival_age = max(0.,time.time()-received.timestamp()-elapsed) if received else 0.
        health(conn, elapsed, fresh, arrival_age)
        print(json.dumps(dict(event='inference', project=self.number, combinations=len(mapping),
                              ready=fresh, processing_ms=round(elapsed*1000,2))), flush=True)

    def polling_loop(self):
        while not STOP.is_set():
            conn = None
            try:
                conn = connect(self.dsn)
                # Session pooler/direct connections ONLY; transaction poolers lose this lease.
                owner = conn.execute('select pg_try_advisory_lock(%s,%s)',
                                     (74183000,self.number)).fetchone()[0]
                if not owner:
                    conn.close()
                    STOP.wait(15)
                    continue
                assigned = conn.execute('select project_number,enabled from stock_engine.settings where singleton').fetchone()
                if not assigned or assigned[0] != self.number:
                    raise ValueError('Project assignment mismatch')
                stocks = [row[0] for row in conn.execute('select stock_id from stock_engine.stocks').fetchall()]
                if not stocks or any(s not in (self.number*2-1,self.number*2) or s>35 for s in stocks):
                    raise ValueError('Invalid stock assignments')
                loaded_models = load_payloads(conn,'models')
                loaded_calibration = load_payloads(conn,'calibration')
                loaded_latest = load_payloads(conn,'latest')
                with self.lock:
                    self.models, self.calibration, self.latest = loaded_models, loaded_calibration, loaded_latest
                watermark = dict.fromkeys(stocks)
                last_origin = {}
                last_full = time.monotonic()
                while not STOP.is_set():
                    enabled = conn.execute('select enabled from stock_engine.settings where singleton').fetchone()[0]
                    if not enabled:
                        with self.lock:
                            self.owner = False
                            self.latest = {}
                        STOP.wait(5)
                        continue
                    if time.monotonic()-last_full>86400:
                        watermark = dict.fromkeys(stocks)
                        last_full = time.monotonic()
                    # Drain async responses promptly instead of waiting for the next SQL minute.
                    conn.execute('select stock_engine.collect_responses()')
                    changed = []
                    for stock in stocks:
                        old = self.prices.get(stock,(np.array([],dtype=np.int64),np.array([],dtype=float)))
                        data, watermark[stock] = read_prices(conn,stock,old,watermark[stock])
                        with self.lock:
                            self.prices[stock] = data
                        if len(data[0]) and last_origin.get(stock) != data[0][-1]:
                            changed.append(stock)
                            last_origin[stock] = data[0][-1]
                    with self.lock:
                        self.owner = True
                    if changed:
                        self.infer(conn,changed)
                        check_outcomes(conn)
                    STOP.wait(2)
            except Exception as exc:
                print(json.dumps(dict(event='project_error',project=self.number,error=type(exc).__name__)),flush=True)
            finally:
                with self.lock:
                    self.owner = False
                if conn:
                    conn.close()
            STOP.wait(5)

    def train(self):
        started = time.monotonic()
        try:
            prices, _, _ = self.snapshot()
            with connect(self.dsn) as conn:
                for stock,(times,values) in prices.items():
                    if len(times)<200:
                        continue
                    prepared = prepare_series(times,values)
                    for style,ranges,horizons in [('short',SHORT_RANGES,SHORT_HORIZONS),('long',LONG_RANGES,LONG_HORIZONS)]:
                        for window in ranges:
                            if STOP.is_set():
                                return
                            fitted = train_range(times,values,style,window,horizons,prepared)
                            for value in fitted.values():
                                value.setdefault('trained_through',int(times[-1]))
                            mapping = {(stock,style,window,h):v for h,v in fitted.items()}
                            save_payloads(conn,'models',mapping)
                            with self.lock:
                                self.models.update(mapping)
                conn.execute('''update stock_engine.ml_v2_health set last_training=now(),
                    training_ms=%s where singleton''',((time.monotonic()-started)*1000,))
        except Exception as exc:
            print(json.dumps(dict(event='training_error',project=self.number,error=type(exc).__name__)),flush=True)
        finally:
            self.training = False
            if time.monotonic()-started>600:
                print(json.dumps(dict(event='training_schedule_overrun',project=self.number)),flush=True)

    def calibrate(self):
        try:
            with connect(self.dsn) as conn:
                check_outcomes(conn)
                rows = conn.execute('''select stock_id,style,analysis_minutes,horizon_minutes,
                    raw_return,actual_return from stock_engine.ml_v2_checks
                    where checked_at is not null and target_at<=now()
                      and origin_at>=now()-interval '180 days'
                    order by target_at''').fetchall()
                groups = {}
                for row in rows:
                    groups.setdefault(tuple(row[:4]),[]).append(tuple(row[4:]))
                _, models, _ = self.snapshot()
                mapping = {key:calibrate(groups.get(key,[])[-200:]) for key in models}
                if mapping:
                    save_payloads(conn,'calibration',mapping)
                    with self.lock:
                        self.calibration.update(mapping)
                conn.execute('update stock_engine.ml_v2_health set last_calibration=now() where singleton')
                conn.execute("delete from stock_engine.ml_v2_checks where origin_at<now()-interval '180 days'")
        except Exception as exc:
            print(json.dumps(dict(event='calibration_error',project=self.number,error=type(exc).__name__)),flush=True)
        finally:
            self.calibrating = False


def scheduler(projects):
    # Training cannot block the inference threads or the HTTP cache reader.
    with ThreadPoolExecutor(max_workers=int(os.environ.get('ML_TRAIN_WORKERS','2'))) as training, \
         ThreadPoolExecutor(max_workers=2) as calibration:
        while not STOP.is_set():
            now = time.monotonic()
            for p in projects:
                if not p.owner:
                    continue
                if not p.training and now>=p.next_train:
                    p.training=True
                    p.next_train=now+600
                    training.submit(p.train)
                if not p.calibrating and now>=p.next_calibration:
                    p.calibrating=True
                    p.next_calibration=now+10800
                    calibration.submit(p.calibrate)
            STOP.wait(2)


def cached_result(projects, key):
    stock = key[0]
    p = projects.get((stock+1)//2)
    if p is None:
        return dict(status='unavailable',signal='Wait',reason='Stock project is not configured')
    with p.lock:
        result = dict(p.latest.get(key,dict(status='training',signal='Wait',reason='Initial forecast is being prepared')))
        owner = p.owner
    if not owner or time.time()/60-result.get('origin_minute',0)>3:
        return dict(status='stale',signal='Wait',reason='Waiting for fresh prices and an active worker')
    if time.time()-result.get('computed_at',0)>180:
        return dict(status='stale',signal='Wait',reason='Saved prediction has not refreshed')
    return result


def serve(projects, token, host, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_GET(self):
            path=urlparse(self.path)
            if path.path=='/health':
                self.reply(200,dict(status='running',configured_projects=len(projects),
                                    active_projects=sum(p.owner for p in projects.values()),
                                    combinations_per_stock=len(COMBINATIONS)))
                return
            if not hmac.compare_digest(self.headers.get('Authorization',''), 'Bearer '+token):
                self.reply(401,dict(error='Unauthorized'))
                return
            if path.path!='/forecast':
                self.reply(404,dict(error='Not found'))
                return
            try:
                args=parse_qs(path.query,strict_parsing=True,max_num_fields=4)
                stock=int(args['stock_id'][0]); style=args['style'][0]
                window=int(args['analysis_minutes'][0]); horizon=int(args['horizon_minutes'][0])
                if not 1<=stock<=35 or (style,window,horizon) not in COMBINATIONS:
                    raise ValueError('Unsupported selection')
                result=cached_result(projects,(stock,style,window,horizon))
                self.reply(200,dict(stock_id=stock,style=style,analysis_minutes=window,
                                    horizon_minutes=horizon,forecast=result))
            except (ValueError,KeyError,IndexError):
                self.reply(400,dict(error='Unsupported stock/range/horizon'))

        def reply(self,status,value):
            body=json.dumps(value,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers(); self.wfile.write(body)
    server=ThreadingHTTPServer((host,port),Handler)
    server.daemon_threads=True
    server.timeout=1
    while not STOP.is_set():
        server.handle_request()
    server.server_close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='0.0.0.0')
    parser.add_argument('--port',type=int,default=int(os.environ.get('PORT','8080')))
    args=parser.parse_args()
    config=json.loads(os.environ.get('STOCK_ML_PROJECTS_JSON','{}'))
    token=os.environ.get('STOCK_ML_API_TOKEN','')
    if len(token)<32 or not config:
        parser.error('Set project connection secrets and an API token of at least 32 characters')
    projects={int(n):Project(int(n),dsn) for n,dsn in config.items()}
    if any(not 1<=n<=18 for n in projects):
        parser.error('Invalid project number')
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:STOP.set())
    for p in projects.values():
        threading.Thread(target=p.polling_loop,daemon=True).start()
    threading.Thread(target=scheduler,args=(list(projects.values()),),daemon=True).start()
    serve(projects,token,args.host,args.port)


if __name__=='__main__':
    main()
