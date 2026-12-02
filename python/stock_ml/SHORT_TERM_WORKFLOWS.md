# Short-term ML workflows

Torn Helper already reads forecasts and calibration from the stock shards. The all-stock prediction workflow and separate trainer use that contract. Nine backtest batches write to a coordinator schema and invoke one reusable calibration workflow after the final successful batch. The Master Start and Master Stop workflows control new work.

## Setup

- Install the existing realtime schema on each shard. Provision a separate PostgreSQL coordinator and apply `short_term_cycles.sql` with the coordinator's writer role. The schema is restricted to backend access.
- Set Actions secrets `STOCK_ML_COORDINATOR_DSN` and `STOCK_ML_PROJECTS_JSON`. The latter maps shard numbers 1–18 to their PostgreSQL URLs. Keep the connections and all other credentials out of caches and logs.
- After checking price ingestion and preventing overlapping legacy writers, set `SHORT_TERM_ML_ENABLED=true` and run **Short-term ML master start**. The coordinator defaults to stopped.

## Operation and recovery

- Master Start dispatches all-stock prediction. The separate timer job runs alongside prediction and queues the next run after five minutes while the coordinator is enabled. Manual prediction dispatch also requires the coordinator to be enabled. Training uses a 30-minute schedule. Backtests start at minute 17 every six hours, UTC. Each run anchors its cycle to the six-hour window of its GitHub creation timestamp. GitHub may delay or drop scheduled work. If delays span a cycle boundary, dispatch the missing batch manually with the original UTC cycle timestamp.
- Each backtest stock runs in its own Python process, with 30 daily, ordered out-of-sample origins. Each fit sees observations strictly before its origin. Missing exact prices are excluded. A fold with no valid configurations is left incomplete. Completed folds are persisted individually. Retry a failed batch with the same cycle to resume.
- The coordinator checks stored folds before accepting a batch. The ninth completed batch records one due time 60 seconds in the future. Calibration uses a database lock and per-stock checkpoints. After a runner interruption, rerun the final batch or dispatch the calibration workflow with the completed cycle. Duplicate invocations cannot run calibration concurrently, and a completed cycle is skipped. Cross-database publication is retryable and may reapply an identical per-stock correction after an interruption.
- Master Stop prevents new prediction and training jobs when they reach their coordinator check. It stops backtest and calibration at their next checkpoint and invalidates the current backtest cycle, including after restart. A running operation can finish its current unit of work. Use GitHub's run cancellation for an immediate stop.
- These workflows preserve the existing price and model stores. Backtesting reads no more than 180 days of prices. The existing collectors remain responsible for ingestion and retention.

- Live training reads the latest completed backtest cycle. With at least 20 results for a stock/window/horizon, backtest error must beat a flat-price baseline before the trained model can issue directional signals. Training can bootstrap before a cycle finishes.
- Backtesting scores the linear trend independently of ML. Calibration publishes separate corrections for each method after holdout checks. Backend trend forecasts keep their Wait signal even when a correction is active.

- Master Start dispatches prediction, training, and all nine backtest batches. The batches share one exact UTC timestamp, and the final batch triggers calibration, which triggers another training run. Retry a Master Start batch with the original timestamp and `exact_cycle` enabled. Training, backtesting, and calibration require `SHORT_TERM_ML_ENABLED=true`.
- Master Stop disables the coordinator and cancels active and queued runs, including calibration and training jobs called by a backtest workflow.
