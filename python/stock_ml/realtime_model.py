"""Vectorized, causal minute features and purged direct-return Ridge models."""
import hashlib
import json
import numpy as np

VERSION = 'minute-adaptive-linear-v1'
SHORT_RANGES = (720, 1080, 1440, 4320, 10080, 43200)
LONG_RANGES = tuple(d * 1440 for d in (7, 15, 30, 60, 90, 120, 150, 180))
SHORT_HORIZONS = tuple(h * 60 for h in (1, 3, 6, 12, 18, 24))
LONG_HORIZONS = tuple(h * 60 for h in (168, 336, 504, 672))
RIDGE_ALPHAS = (.001, .01, .1, 1.0, 10.0)
COMBINATIONS = tuple((style, r, h) for style, ranges, horizons in
                     (('short', SHORT_RANGES, SHORT_HORIZONS),
                      ('long', LONG_RANGES, LONG_HORIZONS)) for r in ranges for h in horizons)


def validate_series(times, prices):
    times = np.asarray(times, dtype=np.int64)
    prices = np.asarray(prices, dtype=np.float64)
    if (len(times) != len(prices) or not len(times) or np.any(np.diff(times) <= 0)
            or np.any(prices <= 0) or not np.all(np.isfinite(prices))):
        raise ValueError('Invalid minute observations')
    return times, prices


def exact(times, prices, queries):
    queries = np.asarray(queries, dtype=np.int64)
    idx = np.searchsorted(times, queries)
    clipped = np.minimum(idx, len(times) - 1)
    return np.where((idx < len(times)) & (times[clipped] == queries), prices[clipped], np.nan)


def prepare_series(times, prices):
    times, prices = validate_series(times, prices)
    logs = np.log(prices)
    adjacent = np.r_[0., np.where(np.diff(times) == 1, np.diff(logs) ** 2, 0.)]
    adjacent_count = np.r_[0, (np.diff(times) == 1).astype(int)]
    return dict(times=times, prices=prices, logs=logs,
                sums=np.r_[0., np.cumsum(logs)], squares=np.r_[0., np.cumsum(logs * logs)],
                rv=np.r_[0., np.cumsum(adjacent)], rc=np.r_[0, np.cumsum(adjacent_count)])


def feature_matrix(times, prices, origins, window, prepared=None):
    """Window (origin-window, origin], real observations only, >=95% coverage."""
    data = prepared if prepared is not None else prepare_series(times, prices)
    times, prices = data['times'], data['prices']
    origins = np.asarray(origins, dtype=np.int64)
    left = np.searchsorted(times, origins - window, side='right')
    right = np.searchsorted(times, origins, side='right')
    count = right - left
    sums, squares = data['sums'], data['squares']
    mean = (sums[right] - sums[left]) / np.maximum(count, 1)
    variance = np.maximum(0, (squares[right] - squares[left]) / np.maximum(count, 1) - mean * mean)
    current = exact(times, prices, origins)
    lags = [min(window - 1, lag) for lag in (1, 5, 15, 60, 240, 1440)]
    changes = [current / exact(times, prices, origins - lag) - 1 for lag in lags]
    first_return = np.minimum(left + 1, right)
    rv, rc = data['rv'], data['rc']
    volatility = np.sqrt((rv[right] - rv[first_return]) /
                         np.maximum(1, rc[right] - rc[first_return]))
    x = np.column_stack([*changes, np.log(current) - mean, np.sqrt(variance),
                         volatility, count / window])
    first = times[np.minimum(left, len(times) - 1)]
    valid = ((count >= np.ceil(window * .95)) & (first <= origins - window + max(1, window // 100))
             & np.all(np.isfinite(x), axis=1))
    return x, valid


def infer(parameters, x):
    return ((np.asarray(x) - np.asarray(parameters['mean'])) / np.asarray(parameters['scale'])) @ np.asarray(parameters['coef']) + parameters['intercept']


def train_range(times, prices, style, window, horizons, prepared=None):
    """Select Ridge, ElasticNet or their linear blend on chronological validation.

    Export remains one standardized linear model, preserving the browser/Python
    inference contract and the existing forecast response shape.
    """
    from sklearn.linear_model import Ridge, ElasticNet
    from sklearn.preprocessing import StandardScaler
    times, prices = validate_series(times, prices)
    stride = 15 if style == 'short' else 60
    origins = times[times % stride == 0]
    if len(origins) > 3000:
        origins = origins[np.linspace(0, len(origins) - 1, 3000).astype(int)]
    x, complete = feature_matrix(times, prices, origins, window, prepared)
    origins, x = origins[complete], x[complete]
    result = {}

    def fit_candidate(family, alpha, design, target):
        if family == 'elastic_net':
            estimator = ElasticNet(alpha=alpha, l1_ratio=.25, max_iter=5000,
                                   selection='cyclic', tol=1e-5)
        else:
            estimator = Ridge(alpha=alpha)
        estimator.fit(design, target)
        return estimator

    for horizon in horizons:
        future = exact(times, prices, origins + horizon)
        matured = np.isfinite(future)
        t, design = origins[matured], x[matured]
        y = future[matured] / exact(times, prices, t) - 1
        if len(t) < 240:
            result[horizon] = {'status': 'insufficient_history',
                               'reason': 'Need 240 matured examples for nested model selection'}
            continue
        boundary_select = t[int(len(t) * .60)]
        boundary_test = t[int(len(t) * .75)]
        train = t + horizon < boundary_select
        select = (t >= boundary_select) & (t + horizon < boundary_test)
        test = t >= boundary_test
        if train.sum() < 100 or select.sum() < 30 or test.sum() < 50:
            result[horizon] = {'status': 'insufficient_history',
                               'reason': 'Not enough rows after nested horizon purges'}
            continue

        selection_scaler = StandardScaler().fit(design[train])
        z_train = selection_scaler.transform(design[train])
        z_select = selection_scaler.transform(design[select])
        candidates = [('ridge', alpha) for alpha in RIDGE_ALPHAS]
        candidates += [('elastic_net', alpha) for alpha in (.00005, .0001, .0005, .001)]
        fitted, scores = {}, {}
        for family, alpha in candidates:
            key = (family, alpha)
            fitted[key] = fit_candidate(family, alpha, z_train, y[train])
            scores[key] = float(np.mean(np.abs(y[select] - fitted[key].predict(z_select))))

        best_ridge = min((k for k in fitted if k[0] == 'ridge'),
                         key=lambda k: (scores[k], k[1]))
        best_elastic = min((k for k in fitted if k[0] == 'elastic_net'),
                           key=lambda k: (scores[k], k[1]))
        blend_key = ('ridge_elastic_blend', 0.0)
        scores[blend_key] = float(np.mean(np.abs(y[select] -
            (fitted[best_ridge].predict(z_select) + fitted[best_elastic].predict(z_select)) / 2.0)))
        _, selected_family, selected_alpha = min(
            ((score, key[0], key[1]) for key, score in scores.items()),
            key=lambda item: (item[0], item[1], item[2]))

        fit_before_test = t + horizon < boundary_test
        final_scaler = StandardScaler().fit(design[fit_before_test])
        z_fit = final_scaler.transform(design[fit_before_test])
        z_test = final_scaler.transform(design[test])
        if selected_family == 'ridge_elastic_blend':
            ridge_model = fit_candidate('ridge', best_ridge[1], z_fit, y[fit_before_test])
            elastic_model = fit_candidate('elastic_net', best_elastic[1], z_fit, y[fit_before_test])
            test_prediction = (ridge_model.predict(z_test) + elastic_model.predict(z_test)) / 2.0
        else:
            final_model = fit_candidate(selected_family, selected_alpha, z_fit, y[fit_before_test])
            test_prediction = final_model.predict(z_test)
        error = y[test] - test_prediction
        mae, baseline = float(np.mean(np.abs(error))), float(np.mean(np.abs(y[test])))
        q90 = float(np.quantile(np.abs(error), .9))
        metrics = dict(mae=mae, baseline_mae=baseline, error_q90=q90,
                       training_rows=int(train.sum()), selection_rows=int(select.sum()),
                       validation_rows=int(test.sum()), selected_family=selected_family,
                       selected_alpha=float(selected_alpha), selection_mae=float(min(scores.values())),
                       last_training_target=int((t[fit_before_test] + horizon).max()),
                       first_validation_origin=int(boundary_test),
                       approved=bool(baseline > 0 and mae < baseline * .98))

        live_scaler = StandardScaler().fit(design)
        z_all = live_scaler.transform(design)
        if selected_family == 'ridge_elastic_blend':
            ridge_live = fit_candidate('ridge', best_ridge[1], z_all, y)
            elastic_live = fit_candidate('elastic_net', best_elastic[1], z_all, y)
            coef = (ridge_live.coef_ + elastic_live.coef_) / 2.0
            intercept = float((ridge_live.intercept_ + elastic_live.intercept_) / 2.0)
        else:
            live_model = fit_candidate(selected_family, selected_alpha, z_all, y)
            coef, intercept = live_model.coef_, float(live_model.intercept_)
        parameters = dict(mean=live_scaler.mean_.tolist(), scale=live_scaler.scale_.tolist(),
                          coef=np.asarray(coef).tolist(), intercept=intercept)
        model_id = hashlib.sha256(json.dumps(
            dict(parameters=parameters, family=selected_family, alpha=selected_alpha),
            sort_keys=True).encode()).hexdigest()[:20]
        result[horizon] = dict(status='ready', parameters=parameters, metrics=metrics,
                               model_id=model_id, trained_through=int(times[-1]),
                               model_family=selected_family)
    return result

def baseline_forecast(times, prices, origin, window, horizon):
    """Unvalidated trend fallback: forecasts from the selected real-price window only."""
    times, prices = validate_series(times, prices)
    left = np.searchsorted(times, origin - window, side='right')
    right = np.searchsorted(times, origin, side='right')
    sample_t, sample_p = times[left:right], prices[left:right]
    required = int(np.ceil(window * .95))
    window_start = int(origin - window)
    first_minute = int(sample_t[0]) if len(sample_t) else None
    coverage = float(len(sample_t) / max(window, 1))
    if (len(sample_t) < required or not len(sample_t) or
            sample_t[0] > window_start + max(1, window // 100)):
        return dict(status='insufficient_history', signal='Wait',
                    reason=(f'Selected input window incomplete: {len(sample_t)}/{window} '
                            f'minutes ({coverage:.1%}); requires {required} observations; '
                            f'first={first_minute}, required_from<={window_start + max(1, window // 100)}'),
                    available_points=int(len(sample_t)), required_points=int(required),
                    coverage_ratio=coverage, first_minute=first_minute,
                    window_start_minute=window_start, latest_minute=int(origin))
    x = (sample_t - origin).astype(np.float64)
    y = np.log(sample_p)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 0:
        return dict(status='unavailable', signal='Wait',
                    reason='Not enough distinct timestamps for baseline forecast')
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    intercept = y_mean - slope * x_mean
    residuals = y - (intercept + slope * x)
    residual_q90 = float(np.quantile(np.abs(residuals), .90))
    predicted_return = float(np.expm1(np.clip(slope * horizon, -0.405465, 0.405465)))
    uncertainty = float(min(.5, max(.003, residual_q90 * np.sqrt(1 + horizon / max(window, 1)))))
    if not np.isfinite(predicted_return) or not np.isfinite(uncertainty):
        return dict(status='unavailable', signal='Wait',
                    reason='Baseline forecast is numerically unstable')
    return dict(status='ready', signal='Wait', predicted_return=predicted_return,
                raw_return=predicted_return, error_q90=uncertainty,
                forecast_method='unvalidated_linear_trend',
                model_id=None, calibrated=False, calibration_samples=0,
                training_status='insufficient_history',
                training_reason='A validated ML model is not available; showing a trend-only fallback',
                validation=None)


def apply_trend_calibration(trend, calibration):
    if trend['status'] != 'ready' or not calibration or not calibration['active']:
        return trend
    value = trend['raw_return'] * calibration['scale'] + calibration['bias']
    if not np.isfinite(value) or abs(value) > .5:
        return trend
    return dict(trend, predicted_return=value, calibrated=True,
                error_q90=calibration['error_q90'], calibration_samples=calibration['samples'])


def analyze_drawdown_recovery(times, prices, analysis_days=30, outcome_days=7):
    """Backtest 2/3/4/5% drawdowns using archived hourly observations.

    Only events in the selected analysis period with a fully matured forward
    outcome are counted. Returns include the 0.1% selling fee and 0.05% slippage on each side.
    """
    times = np.asarray(times, dtype=np.int64)
    prices = np.asarray(prices, dtype=np.float64)
    if (len(times) < (analysis_days + outcome_days) * 24
            or len(times) != len(prices) or np.any(np.diff(times) <= 0)
            or np.any(prices <= 0) or not np.all(np.isfinite(prices))):
        return None
    anchor = int(times[-1])
    analysis_minutes = analysis_days * 1440
    outcome_minutes = outcome_days * 1440
    current_left = np.searchsorted(times, anchor - analysis_minutes, side='left')
    current_high = float(np.max(prices[current_left:]))
    current_drawdown = float(prices[-1] / current_high - 1)
    event_start = anchor - (analysis_days + outcome_days) * 1440
    mature_before = anchor - outcome_minutes
    thresholds = []
    for threshold in (2, 3, 4, 5, 6, 8, 10, 12, 15):
        armed = True
        returns = []
        for i in range(len(times)):
            stamp = int(times[i])
            if stamp < event_start or stamp > mature_before:
                continue
            left = np.searchsorted(times, stamp - analysis_minutes, side='left')
            peak = float(np.max(prices[left:i + 1]))
            drawdown = float(prices[i] / peak - 1)
            depth = threshold / 100
            if drawdown > -depth / 2:
                armed = True
                continue
            if not armed or drawdown > -depth:
                continue
            armed = False
            target = stamp + outcome_minutes
            pos = int(np.searchsorted(times, target, side='left'))
            choices = [j for j in (pos - 1, pos) if 0 <= j < len(times)]
            if not choices:
                continue
            exit_index = min(choices, key=lambda j: abs(int(times[j]) - target))
            if abs(int(times[exit_index]) - target) > 120:
                continue
            returns.append(float(prices[exit_index] * .9985 / (prices[i] * 1.0005) - 1))
        values = np.asarray(returns, dtype=np.float64)
        count = int(len(values))
        profitable = int(np.sum(values >= .01))
        win_rate = float(profitable / count) if count else 0.
        average = float(np.mean(values)) if count else 0.
        median = float(np.median(values)) if count else 0.
        p25 = float(np.quantile(values, .25)) if count else 0.
        p10 = float(np.quantile(values, .10)) if count else 0.
        thresholds.append(dict(threshold=threshold, events=count, profitable=profitable,
            win_rate=win_rate, mean_net=average, median_net=median, p25_net=p25,
            p10_net=p10, qualified=bool(count >= 5 and win_rate >= .60
                and average >= .01 and p25 >= .01)))
    qualified = [row for row in thresholds if row['qualified']]
    best = max(qualified, key=lambda row: (row['p25_net'], row['mean_net'])) if qualified else None
    if best:
        reason = (f"Historical {best['threshold']}% drawdowns: {best['events']} matured "
                  f"seven-day examples; {best['win_rate']:.0%} returned at least 1% net, "
                  f"mean {best['mean_net']:.2%}, lower quartile {best['p25_net']:.2%}.")
    else:
        reason = ("No tested 2%–15% drawdown threshold has enough matured seven-day "
                  "evidence to meet the 1% net-profit test.")
    return dict(version='drawdown-recovery-v1', as_of=anchor,
        analysis_days=analysis_days, outcome_days=outcome_days,
        current_drawdown=current_drawdown, current_high=current_high,
        current_price=float(prices[-1]), thresholds=thresholds,
        best_threshold=best['threshold'] if best else None, reason=reason)

import math


def analyze_price_scenarios(times, prices, predicted_return, error_q90, analysis_days=30, outcome_days=7):
    """Estimate up/sideways/down scenario shares from forecast error, plus explicit reversal context.

    Scenario shares use a normal-error approximation to the model's absolute q90 error;
    they are indicative, not calibrated event probabilities.
    """
    times = np.asarray(times, dtype=np.int64)
    prices = np.asarray(prices, dtype=np.float64)
    if (len(times) < 25 or len(times) != len(prices) or np.any(np.diff(times) <= 0)
            or np.any(prices <= 0) or not np.all(np.isfinite(prices))
            or not np.isfinite(predicted_return) or not np.isfinite(error_q90)):
        return None
    anchor = int(times[-1])
    current = float(prices[-1])
    def at_or_before(minutes):
        idx = int(np.searchsorted(times, anchor - minutes, side='right')) - 1
        return float(prices[idx]) if idx >= 0 else None
    p1d, p3d, p7d = (at_or_before(d * 1440) for d in (1, 3, outcome_days))
    left = int(np.searchsorted(times, anchor - analysis_days * 1440, side='left'))
    high = float(np.max(prices[left:]))
    drawdown = current / high - 1
    r1d = current / p1d - 1 if p1d else None
    r3d = current / p3d - 1 if p3d else None
    r7d = current / p7d - 1 if p7d else None
    # A q90 absolute-error estimate is converted to an approximate normal sigma.
    sigma = max(float(error_q90) / 1.645, 0.001)
    def cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    down = cdf((-0.01 - predicted_return) / sigma)
    up = 1.0 - cdf((0.01 - predicted_return) / sigma)
    sideways = max(0.0, 1.0 - down - up)
    total = down + sideways + up
    down, sideways, up = down / total, sideways / total, up / total
    near_high = drawdown > -0.02
    momentum_fading = (r1d is not None and r3d is not None and r1d < 0 and r3d > 0)
    extended = near_high and (momentum_fading or (r1d is not None and r1d <= 0))
    if extended:
        risk = 'elevated'
        risk_reason = 'Price is within 2% of its 30-day high and short-term momentum is flat or weakening.'
    elif near_high:
        risk = 'watch'
        risk_reason = 'Price is within 2% of its 30-day high; a pullback is possible even while momentum remains positive.'
    else:
        risk = 'normal'
        risk_reason = 'Price is not currently within 2% of its 30-day high.'
    return dict(version='scenario-risk-v1', analysis_days=analysis_days, outcome_days=outcome_days,
        expected_return=float(predicted_return), error_q90=float(error_q90), approximate_sigma=sigma,
        probabilities=dict(up=up, sideways=sideways, down=down),
        scenario_returns=dict(upside_threshold=0.01, downside_threshold=-0.01),
        current_drawdown=drawdown, current_high=high, return_1d=r1d, return_3d=r3d, return_7d=r7d,
        near_30d_high=near_high, momentum_fading=bool(momentum_fading),
        reversal_risk=risk, reversal_reason=risk_reason,
        probability_note='Approximate scenario shares from a normal-error assumption using absolute q90 forecast error; not calibrated probabilities.')

def calibrate(rows):
    """rows: raw predicted return, observed return; matured, nonoverlapping only."""
    if len(rows) < 20:
        return dict(scale=1., bias=0., error_q90=None, samples=len(rows), active=False)
    data = np.asarray(rows, dtype=float)
    raw, actual = data[:, 0], data[:, 1]
    split = int(len(data) * .7)
    if len(data) - split < 6:
        return dict(scale=1., bias=0., error_q90=None, samples=len(rows), active=False)
    def fit(a, b):
        scale = float(np.clip(np.dot(a, b) / (np.dot(a, a) + 1e-9), 0, 1))
        bias = float(np.clip(np.median(b - scale * a), -.02, .02))
        return scale, bias
    scale, bias = fit(raw[:split], actual[:split])
    corrected = raw[split:] * scale + bias
    approved = bool(np.mean(abs(actual[split:] - corrected)) < np.mean(abs(actual[split:] - raw[split:])))
    q90 = float(np.quantile(abs(actual[split:] - corrected), .9))
    # Do not refit on the calibration holdout after evaluating it.
    return dict(scale=scale if approved else 1., bias=bias if approved else 0.,
                error_q90=q90 if approved else None, samples=len(rows), active=approved)



def _tree_value(tree, x, hgb=False):
    node=0
    while True:
        if hgb and tree.get("is_leaf",[])[node]:
            return float(tree["value"][node])
        feature=int(tree["feature"][node])
        if feature<0:
            return float(tree["value"][node])
        node=int(tree["left"][node] if float(x[feature])<=float(tree["threshold"][node]) else tree["right"][node])


def infer_exported(parameters, x):
    kind=parameters.get("kind")
    if kind=="linear":
        scale=np.asarray(parameters["scale"],dtype=float)
        safe=np.where(scale>0,scale,1.0)
        return float(((np.asarray(x,dtype=float)-np.asarray(parameters["mean"],dtype=float))/safe)
                     @np.asarray(parameters["coef"],dtype=float)+float(parameters["intercept"]))
    if kind=="forest":
        return float(np.mean([_tree_value(tree,x) for tree in parameters["trees"]]))
    if kind=="hist_gradient_boosting":
        return float(parameters["baseline"]+parameters["learning_rate"]*
                     sum(_tree_value(tree,x,True) for tree in parameters["trees"]))
    if kind=="ensemble":
        return float(np.median([infer_exported(member,x) for member in parameters["members"].values()]))
    raise ValueError("Unsupported browser inference model format")


def infer_model(model, x):
    parameters=model.get("parameters",{})
    if model.get("inference_format")=="tree-json-v1" or parameters.get("kind"):
        return infer_exported(parameters,x)
    return float(infer(parameters,x))


def make_result(model, calibration, x, coverage_ok):
    if not coverage_ok:
        return dict(status='insufficient_history', signal='Wait', reason='Selected input window is incomplete')
    if not model or model.get('status') != 'ready':
        return dict(status=model.get('status', 'training') if model else 'training', signal='Wait',
                    reason=model.get('reason', 'Initial model is training') if model else 'Initial model is training')
    raw = float(infer_model(model, x))
    cal = calibration or dict(scale=1., bias=0., error_q90=None, active=False, samples=0)
    if cal.get('model_id') and cal.get('model_id') != model.get('model_id'):
        cal = dict(scale=1., bias=0., error_q90=None, active=False, samples=0)
    value = raw * cal['scale'] + cal['bias']
    if not np.isfinite(value) or abs(value) > .5:
        return dict(status='unavailable', signal='Wait', reason='Prediction outside supported bounds')
    uncertainty = max(model['metrics']['error_q90'], cal.get('error_q90') or 0.)
    approved = model['metrics']['approved']
    signal = 'Buy' if approved and value - uncertainty > .003 else 'Sell' if approved and value + uncertainty < -.003 else 'Wait'
    return dict(status='ready', signal=signal, predicted_return=value, raw_return=raw,
                error_q90=uncertainty, model_id=model['model_id'], validation=model['metrics'],
                calibrated=cal.get('active', False), calibration_samples=cal.get('samples', 0))
