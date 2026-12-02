# Free GitHub Actions deployment: Python-only predictions

No always-on host, credit card, Hugging Face Space or laptop is needed for the
scheduled compute in this public repository using standard GitHub-hosted Linux
runners. GitHub usage policies and account limits still apply. Private repositories
have different included minutes; this is configured for public Torn-Helper.

All fitting, validation, error calibration and predicted-price arithmetic run in
Python. Supabase stores observed prices and Python outputs. The Edge endpoint
only authenticates the user and reads a saved JSON result. It does not calculate a
forecast. Clicking a selector never starts training or falls back to JavaScript/SQL
predictions. The stock page now uses Python exclusively for predicted prices.

## Schedule and limits

`.github/workflows/stock-python-ml.yml` requests a run every five minutes (offset
from the start of the hour). Each finite run:

1. Loads recorded prices for each configured shard.
2. Compares matured issued forecasts against their exact future observations.
3. Runs calibration if at least three hours have elapsed since successful calibration.
4. Retrains if at least ten minutes have elapsed since successful training.
5. Calculates and stores every one of the 104 selector combinations for each stock.

Due times are saved in each project's health row, not inferred from whether the
workflow started at an exact clock minute. Consequently retraining/calibration run
on the first available job after they become due. They can be later than ten minutes
or three hours. Jobs cannot overlap; one failing project does not prevent writes
for healthy projects, and the job reports a failing exit status for failures.

GitHub's minimum scheduled interval is five minutes. Runs can be delayed or dropped;
schedules can disable after 60 days without repository activity. This configuration
cannot promise minute-by-minute predictions or a prediction within ten seconds of
every price update. It deliberately does not use infinite loops, external keep-alive
pings or Actions runners as permanent servers. Supabase collection continues every
minute independently. The website polls saved results while open. Results expire
after 15 minutes and then show Wait; the price timestamp remains visible.

The existing local CPU benchmark is for the always-on model math, not this Actions
job's end-to-end duration. Cold-start package installation, data retrieval, training,
queueing, database writes and browser delivery take additional time.

## Database ownership

A stock's predictions are stored ONLY in the project that holds that stock's data:

| Project | Stock IDs | Tickers |
|---|---|---|
| sg1 | 1, 2 | TSB, TCI |
| sg2 | 3, 4 | SYS, LAG |
| sg3 | 5, 6 | IOU, GRN |
| sg4 | 7, 8 | THS, YAZ |
| sg5 | 9, 10 | TCT, CNC |
| sg6 | 11, 12 | MSG, TMI |
| sg7 | 13, 14 | TCP, IIL |
| sg8 | 15, 16 | FHG, SYM |
| sg9 | 17, 18 | LSC, PRN |
| sg10 | 19, 20 | EWM, TCM |
| sg11 | 21, 22 | ELT, HRG |
| sg12 | 23, 24 | TGP, MUN |
| sg13 | 25, 26 | WSU, IST |
| sg14 | 27, 28 | BAG, EVL |
| sg15 | 29, 30 | MCS, WLT |
| sg16 | 31, 32 | TCC, ASS |
| sg17 | 33, 34 | CBD, LOS |
| sg18 | 35 | PTS |

Each assigned project's private `stock_engine` schema holds:

- `prices`: observed market data, retained for 180 days.
- `ml_v2_models`: latest Python model parameters and validation per combination.
- `ml_v2_latest`: latest Python predictions per combination.
- `ml_v2_checks`: immutable, nonoverlapping forward-check snapshots and outcomes.
- `ml_v2_calibration`: Python error corrections and sample counts.
- `ml_v2_health`: job timing and progress.

The main Torn-Helper database is reserved for authentication and non-stock app data.
It contains **no stock-specific tables, functions, RPCs or scheduled jobs**. All
legacy main-project stock tables (including holdings snapshots, forecasts,
calibration, paper research and practice-trading records), stock RPCs and
stock-named cron jobs have been removed. The old practice account's 1 account,
1 position and 3 orders were verified field-for-field in the separate
`stock_central` backend before its main-database copies were dropped.

No historical stock-price rows were copied during cutover. The main project may
host stateless authenticated Edge gateways, but those handlers read from or write
only to the dedicated stock backends. Real Torn holdings are fetched directly
from the user's Torn API key and are not persisted in the main database.

Charts and live tiles use the assigned stock projects through `stock-shard-data`;
short-term Python forecasts use the shard ML tables through
`stock-python-forecast`; weekly prices and long-term forecasts use the dedicated
long-term DB. Practice cash, positions and orders live in the separate
`stock price` project's `stock_central` schema. There is no main-database
fallback or source of record for stock data.

## Step 1: install the shard schema

Run **`actions_setup.sql` in sg1 through sg18**. This includes the v2 table creation
and disables only the old `stock-engine-analysis` SQL baseline job. It preserves
existing prices and models, and does not change live collection or backfill.
It is safe to rerun. sg1/sg2 already have v2 tables, but use this script to disable
the SQL baseline as well. The Python runner also disables that baseline when it
successfully connects to an enabled assigned shard.

## Step 2: add the GitHub secret

Open the repository's **Settings → Secrets and variables → Actions → New repository
secret**. Add `STOCK_ML_PROJECTS_JSON` containing a JSON mapping of project numbers
to PostgreSQL URLs:

```json
{
  "1": "postgresql://postgres.PROJECT_REF:URL_ENCODED_PASSWORD@SESSION_POOLER_HOST:5432/postgres",
  "2": "postgresql://postgres.PROJECT_REF:URL_ENCODED_PASSWORD@SESSION_POOLER_HOST:5432/postgres"
}
```

Replace with actual per-project session-pooler URLs from Supabase's Connect panel,
then add entries 3 through 18. You can start with sg1/sg2. Do not use the main
project's connection string. Project assignment is verified before stock writes.
Session-pooler or direct connections are required for the per-project advisory
lease; transaction-pooler connections are unsuitable. The initial setup expects
the project's postgres connection because it calls private collector helpers.

This secret is not a Torn API key, project HTTPS URL or publishable key. URL-encode
password characters. Never paste actual credentials into source, issues or chat.
The workflow runs on main only, never on pull requests, and uses pinned Actions.
It does not print the mapping or raw database exception messages.

## Step 3: let the website read the results

In the **original/main Supabase project**, add this Edge Function secret:

`STOCK_ML_READ_PROJECTS_JSON`

Its value maps the same project numbers to their database URLs. You can initially
use the same mapping; preferably provision read-only database credentials with SELECT grants and a role-scoped RLS read policy on
`stock_engine.ml_v2_latest` for this reader. The endpoint only performs SELECTs,
with a read-only transaction, bound query parameters and a short statement timeout.
It authenticates the signed-in user before looking up the stock's project.

The function is `stock-python-forecast`. Deploy its current source if it has not
already been deployed:

```sh
supabase functions deploy stock-python-forecast --project-ref caxhhhtrlqfuatraamto
```

The previous `STOCK_ML_SERVICE_URL` and `STOCK_ML_API_TOKEN` are not used in Actions
mode. No public Python server is required. Never use `VITE_` names for these secrets.
No prediction-writing database credential belongs in the browser.

## Step 4: run and verify

In GitHub **Actions → Python stock ML → Run workflow**, choose main and optionally
select force training/calibration. With no repository secret, the workflow displays
a setup notice and skips compute rather than starting failed scheduled jobs.
With a configured secret but a missing schema or bad connection, the run fails and
logs the project number plus error class, without logging passwords.

In the matching stock project's SQL Editor:

```sql
select * from stock_engine.ml_v2_health;
select stock_id,style,analysis_minutes,horizon_minutes,origin_at,
       payload->>'status' as status,payload->>'signal' as signal,
       payload->>'predicted_price' as predicted_price
from stock_engine.ml_v2_latest
order by stock_id,style,analysis_minutes,horizon_minutes;
```

Expect 208 latest rows per two-stock project, or 104 for sg18, once fresh price
observations exist. Not every combination is expected to be ready. The 180-day
input window cannot provide matured training/validation examples with only 180
days retained. Insufficient history and failed validation never force Buy/Sell.
Calibration runs automatically but activates only with enough completed checks
and demonstrated later error improvement. Retraining does not guarantee improvement.

## Public-price cache and free quotas

The workflow keeps a compressed, disposable **copy of public market prices only**
in the Actions cache and updates that cache at most hourly. It reads newly received
minutes and backfill from each shard between cache refreshes. This avoids repeatedly
exporting the entire 180-day history, which would quickly consume free Supabase
egress. Supabase remains the source of record; deleting the cache simply causes a
cold reload. Cache files have validated numeric arrays and cannot load pickles.
Caches older than a day are reloaded from the database. They contain no passwords,
models, predictions, calibration, holdings or other private user data. Public
repository caches may be readable by other repository users, so do not put secrets
or private datasets in this path.

Keep the repository cache quota at its default, do not enable paid extra cache
storage, and monitor Supabase egress/storage. Cache eviction or a cold start can
cause a larger download. Free compute does not remove database/provider quotas.
There is no infinite-runner process or keep-alive service in this workflow.

## Tests

```sh
python -m pip install -r python/stock_ml/requirements.txt
python -m unittest discover -s python/stock_ml -v
```

The earlier always-on Docker service is still available in `REALTIME.md` as an
alternative for a future host, but it is not used by this GitHub Actions deployment.

## Main market-price storage cutover and decommissioning

The main-project price cutover is complete. The legacy minute-price table,
year-minute archive pages, hourly-close cache and public stock cache have been
removed from the main database. No old price rows were copied to any other
database. The legacy price readers, writers, archive functions, calibration
readers and cache-claim helpers have also been dropped.

The old main-project stock collection, archive, inference, replay, calibration,
trade-analysis and long-term analysis Edge endpoints now return HTTP 410 and
cannot resume the retired pipeline. Their source files are retained as explicit
retirement stubs so a future deployment does not restore the old implementation.
All nine stock-named cron jobs were already inactive before this decommissioning.
RLS policies were not changed.

The active stock UI reads live prices and charts through `stock-shard-data`,
Python forecasts through `stock-python-forecast`, and long-term forecasts through
the dedicated long-term backend. The authenticated Torn API endpoints may still
fetch the user's current stock holdings/prices directly from Torn, but do not
persist them in the main database. Practice trading remains in the separate
`stock_central` backend.

This decommission removes the legacy main-database price pipeline only. Other
stock-named account, holdings, forecast, calibration, and practice tables have
not all been dropped in this pass; they require a separate dependency/data audit
before removal. Do not add new stock data to the main database.
