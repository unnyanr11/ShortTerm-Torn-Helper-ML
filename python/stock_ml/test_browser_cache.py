"""Execute the worker's actual Python program against all-stock cache fixtures."""
import json
from pathlib import Path
import time
import unittest
import realtime_model


class BrowserCacheTests(unittest.TestCase):
    def setUp(self):
        worker = (Path(__file__).resolve().parents[2] / 'src/lib/browser-stock-worker.ts').read_text()
        self.program = worker.split('runPythonAsync(`', 1)[1].split('`);', 1)[0]
        self.scope = dict(vars(realtime_model))
        self.minute = int(time.time() // 60)

    def run_stock(self, stock, reset, prices):
        model = dict(status='ready', trained_through=self.minute, model_id='fixture',
                     parameters=dict(mean=[0.]*10, scale=[1.]*10, coef=[0.]*10, intercept=.02),
                     metrics=dict(approved=True, error_q90=.001))
        self.scope['browser_input'] = json.dumps(dict(context_key=f'{stock}:15', reset=reset,
            now=self.minute*60+30, analysis_minutes=15, horizon_minutes=60, prices=prices,
            models=[dict(horizon_minutes=60, model=model, calibration=None)]))
        exec(self.program, self.scope)
        return self.scope['output']

    def test_all_stocks_keep_independent_windows_and_merge_latest_duplicate(self):
        for stock in range(1, 36):
            result = self.run_stock(stock, True, [[self.minute-99+i, 100+stock] for i in range(100)])
            self.assertEqual(result['status'], 'ready')
        changed = self.run_stock(1, False, [[self.minute, 105]])
        self.assertAlmostEqual(changed['predicted_price'], 107.1)
        unchanged = self.run_stock(2, False, [])
        self.assertAlmostEqual(unchanged['predicted_price'], 104.04)
        self.assertEqual(len(self.scope['_price_windows']), 35)

    def test_missing_or_evicted_window_requires_full_reset(self):
        with self.assertRaisesRegex(ValueError, 'History cache expired'):
            self.run_stock(1, False, [])
        for stock in range(1, 259):
            self.run_stock(stock, True, [[self.minute-99+i, 100] for i in range(100)])
        self.assertEqual(len(self.scope['_price_windows']), 256)
        with self.assertRaisesRegex(ValueError, 'History cache expired'):
            self.run_stock(1, False, [[self.minute, 100]])
