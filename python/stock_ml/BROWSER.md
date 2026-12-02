# Browser Python inference

The Stocks page uses Pyodide 0.29.4 with NumPy in a dedicated module worker.
It executes realtime_model.py, the same feature and inference functions used by
the backend. scikit-learn imports are lazy and only used by backend training.

The authenticated stock-python-forecast action `browser` returns saved models,
calibration and real minute prices from the stock's assigned shard. Only public
market/model data leaves the server; PostgreSQL credentials stay in Edge secrets.
All 35 stocks start inference automatically for the selected analysis range and
forecast horizon. Selecting a card changes the chart, not which stocks predict.
Three requests may run concurrently and all use one shared Python worker.
Initial history is loaded once per stock/range, then overlapping price deltas are
polled every 15 seconds while active. Up to 35 compact NumPy price windows are
retained inside the worker; React retains only cursors and forecast results.
Unsupported trained models return their status without downloading history.
The selected stock and board share React Query entries to avoid duplicate work.

Browser results are local and are never written to shared forecasts, evaluation
or calibration tables. Training/outcome validation/calibration continue through
GitHub Actions. Insufficient history, stale prices and old models remain explicit.
The exact selected horizon must exist; shorter horizons are not substituted.

The first runtime/NumPy download can be slow. WebAssembly, CDN or worker failure
falls back to the saved server forecast. Tab suspension stops timely inference.
No ten-second latency guarantee is made without real-device measurement.
