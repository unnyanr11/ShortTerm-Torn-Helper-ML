# Python stock ML worker

**Current deployment:** [GitHub Actions, Python-only predictions](ACTIONS.md).
This requires no always-on Python host. Predictions are scheduled every five minutes,
not every minute. All prediction results remain in their assigned stock projects.


For the minute-update service with 10-minute training, three-hour calibration,
all selector combinations and hosting instructions, use [REALTIME.md](REALTIME.md).
The commands below describe the older batch worker.

This worker adds an actual trained Ridge regression model alongside the existing
SQL mean-reversion baseline. It reads only stored prices, never calls Torn or
Tornsy, and saves each stock's coefficients, validation results and forward
forecasts in its assigned project. It does not migrate holdings, execute trades,
or change website routing. It needs a separate Python host: installing SQL in
Supabase does not start Python.

## Install

Use Python 3.11 or 3.12. From the repository root:

```sh
python -m venv .venv-stock-ml
.venv-stock-ml/bin/python -m pip install -r python/stock_ml/requirements.txt
```

On Windows use `.venv-stock-ml\Scripts\python.exe` instead.
Run `python/stock_ml/setup.sql` in every project's SQL Editor after installing
the collector. Existing prices and baseline forecasts remain unchanged.

Supply `STOCK_ML_PROJECTS_JSON` as an environment secret containing a JSON object:

```json
{"1":"postgresql://postgres.PROJECT_REF:PASSWORD@POOLER_HOST:5432/postgres","2":"postgresql://postgres.PROJECT_REF:PASSWORD@POOLER_HOST:5432/postgres"}
```

Use the actual session-pooler connection string from each project's Connect
panel. URL-encode special characters in passwords. The project URLs supplied
previously are not PostgreSQL credentials. Start with project 1, then add keys
2 through 18. Never commit this mapping, put it in frontend variables, paste it
in an issue, or send it in chat. The initial setup assumes a postgres connection;
a separately scoped database role is preferable for a dedicated production host.

```sh
.venv-stock-ml/bin/python python/stock_ml/worker.py --dry-run
.venv-stock-ml/bin/python python/stock_ml/worker.py
```

Dry-run reads data and fits models but makes no database writes. Normal runs
retrain, publish immutable per-origin forecasts, check matured outcomes against
exact timestamps, and remove forecasts older than 180 days. Models keep only the
latest parameters per stock/range/horizon. A failing project does not stop others;
the overall process exits nonzero if any project failed. Logs exclude raw database
exceptions and connection strings. Protect host and database credentials.

Schedule the normal command hourly using your Python host's scheduler. Configure
the secret in that scheduler's environment, prevent overlapping runs, and monitor
exit status. Do not configure an additional Torn API fetcher. Prices still arrive
through the existing Supabase minute collectors. Python checks outcomes on its
next scheduled run, not every minute.

## Model and limitations

The analysis range comes from `stock_engine.settings.analysis_minutes` (default
seven days). The horizon defaults to 24 hours and must be a multiple of 15 minutes.
Training may use up to 180 days of data, independently of feature lookback and
chart viewing range. Exact quarter-hour observations reduce training size. Every
analysis window must have all its expected quarter-hour prices. No missing prices
are filled. Fresh inference needs a complete recent window; otherwise it waits.

Features include lagged returns, distance from historical mean, volatility and
position in the past range. The target is the observed future return at the exact
horizon. A chronological final-quarter holdout has a horizon-sized purge before
it. Scaling is fit on training data only. Fixed hyperparameters avoid tuning on
the holdout. A model must improve mean absolute return error over a no-change
forecast by at least 2% to issue a Buy or Sell zone. Otherwise it saves a Wait
forecast, including its prediction and validation metrics.

The Buy/Sell threshold includes a 0.1% fee assumption plus 0.2% margin and the
holdout's empirical 90th-percentile absolute error. That error is not a calibrated
probability or guaranteed confidence interval. Sell is a market zone, not a
holding-aware sell instruction. This initial model predicts terminal returns;
it does not promise exact bottoms/peaks or model the full intervening price path.
Retraining incorporates new matured prices, but does not guarantee improvement.
Repeated hourly holdouts overlap and are not independent experiments. These
metrics are research evidence, not proven profitability. Forward checks are
recorded separately and preserve the original issued forecast.

At least 500 matured feature windows, 250 purged training rows, and 100 validation
rows are required. Seven-day features plus a 24-hour horizon require more than a
week of complete data and usually several additional days. Recently initialized
projects may therefore wait while backfill progresses. Do not lower the minimum
just to force a signal.

## Verify

```sh
cd python/stock_ml
python -m unittest -v
```

In each project's SQL Editor after a normal run:

```sql
select stock_id, trained_at, trained_through, metrics
from stock_engine.ml_models;

select stock_id, origin_at, target_at, signal, predicted_price,
       actual_price, absolute_return_error
from stock_engine.ml_forecasts
order by issued_at desc limit 20;
```

New tables use the private `stock_engine` schema and RLS, with no frontend access.
Website integration still requires authenticated backend routing and a display
adapter. This worker cannot run on Supabase SQL Cron or the Deno Edge runtime.
