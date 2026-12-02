"""Causal return model. All timestamps are UTC epoch minutes; gaps stay missing."""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STEP = 15
VERSION = 'python-ridge-v1'


@dataclass
class Fit:
    parameters: dict
    metrics: dict
    prediction: float
    uncertainty: float
    approved: bool


def features(times, prices, analysis_minutes):
    if analysis_minutes < 60 or analysis_minutes > 259200:
        raise ValueError('analysis range must be 60..259200 minutes')
    times = np.asarray(times, dtype=np.int64)
    prices = np.asarray(prices, dtype=float)
    if len(times) != len(prices) or len(times) == 0:
        raise ValueError('empty or mismatched observations')
    if np.any(np.diff(times) <= 0) or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError('observations must be ordered, unique and positive')
    lookup = dict(zip(times.tolist(), prices.tolist()))
    origins, rows = [], []
    # Exact 15-minute samples, including every sample of the analysis range.
    width = int(np.ceil(analysis_minutes / STEP))
    for t in times:
        if t % STEP:
            continue
        past = [lookup.get(int(t - j * STEP)) for j in range(width + 1)]
        if any(p is None for p in past):
            continue
        p = np.asarray(past)
        returns = np.diff(np.log(p[::-1]))
        lags = [min(width, j) for j in (1, 4, 16, 96)]
        rows.append([*(float(p[0] / p[j] - 1) for j in lags),
                     float(p[0] / p.mean() - 1), float(returns.std()),
                     float((p[0] - p.min()) / max(p.max() - p.min(), p[0] * 1e-9))])
        origins.append(int(t))
    return np.asarray(origins, dtype=np.int64), np.asarray(rows, dtype=float)


def fit_model(times, prices, analysis_minutes=10080, horizon_minutes=1440):
    if horizon_minutes < STEP or horizon_minutes % STEP or horizon_minutes > 10080:
        raise ValueError('horizon must be a multiple of 15 minutes, up to 7 days')
    ts, x = features(times, prices, analysis_minutes)
    if len(ts) < 500:
        raise ValueError('need at least 500 complete feature windows')
    lookup = dict(zip(map(int, times), map(float, prices)))
    # The latest observation must itself have complete features.
    latest = max(lookup)
    if ts[-1] != latest:
        raise ValueError('latest analysis window is incomplete')
    valid = np.array([int(t + horizon_minutes) in lookup for t in ts])
    labelled_t, labelled_x = ts[valid], x[valid]
    y = np.array([lookup[int(t + horizon_minutes)] / lookup[int(t)] - 1
                  for t in labelled_t])
    if len(y) < 500:
        raise ValueError('need at least 500 matured targets')
    # Locked chronological holdout, no shuffled rows. Labels from training
    # must mature strictly before the first validation origin.
    split = int(len(y) * .75)
    boundary = labelled_t[split]
    train = labelled_t + horizon_minutes < boundary
    test = labelled_t >= boundary
    if train.sum() < 250 or test.sum() < 100:
        raise ValueError('insufficient purged training/validation observations')
    estimator = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    estimator.fit(labelled_x[train], y[train])
    errors = y[test] - estimator.predict(labelled_x[test])
    mae = float(np.mean(np.abs(errors)))
    baseline_mae = float(np.mean(np.abs(y[test])))
    uncertainty = float(np.quantile(np.abs(errors), .90))
    approved = baseline_mae > 0 and mae < baseline_mae * .98
    metrics = dict(validation_mae=mae, no_change_mae=baseline_mae,
                   validation_rows=int(test.sum()), training_rows=int(train.sum()),
                   first_validation_minute=int(boundary),
                   last_training_target_minute=int((labelled_t[train] + horizon_minutes).max()),
                   approved=approved, absolute_error_q90=uncertainty)
    # Refit only on targets already observed. Report holdout metrics from above,
    # never in-sample scores from this production refit.
    estimator.fit(labelled_x, y)
    scaler, ridge = estimator.steps[0][1], estimator.steps[1][1]
    parameters = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                      coefficients=ridge.coef_.tolist(), intercept=float(ridge.intercept_))
    prediction = predict(parameters, x[-1])
    if not np.isfinite(prediction) or abs(prediction) > .5:
        raise ValueError('implausible model prediction')
    return Fit(parameters, metrics, prediction, uncertainty, approved)


def predict(parameters, row):
    return float(((np.asarray(row) - parameters['mean']) / parameters['scale'])
                 @ np.asarray(parameters['coefficients']) + parameters['intercept'])


def signal(result):
    # Zones, not ownership-aware execution advice. 0.1% fee + 0.2% margin.
    if not result.approved:
        return 'Wait'
    if result.prediction - result.uncertainty > .003:
        return 'Buy'
    if result.prediction + result.uncertainty < -.003:
        return 'Sell'
    return 'Wait'
