from datetime import datetime, timezone
import unittest
from unittest.mock import patch

import numpy as np
from short_term_cycles import batch_stocks, cycle_at, evaluate_fold


class CycleTests(unittest.TestCase):
    def test_batches_cover_all_35_stocks_once(self):
        self.assertEqual([s for batch in range(1, 10) for s in batch_stocks(batch)],
                         list(range(1, 36)))

    def test_cycle_anchor_rounds_to_six_hours_utc(self):
        self.assertEqual(cycle_at(datetime.fromisoformat("2026-12-02T13:05:00+05:30")),
                         datetime(2026, 12, 2, 6, tzinfo=timezone.utc))

    def test_fold_fits_only_before_origin_and_scores_the_exact_target(self):
        times = np.arange(100, 201)
        prices = times.astype(float)
        with patch("short_term_cycles.SHORT_RANGES", (12,)), \
             patch("short_term_cycles.SHORT_HORIZONS", (20,)), \
             patch("short_term_cycles.prepare_series"), \
             patch("short_term_cycles.feature_matrix", return_value=(np.array([[0.]]), [True])), \
             patch("short_term_cycles.infer", return_value=.1), \
             patch("short_term_cycles.train_range", return_value={20: {
                 "status": "ready", "parameters": {}, "model_id": "test"}}) as training:
            result = evaluate_fold(times, prices, 150)
        self.assertEqual(training.call_args.args[0][-1], 149)
        self.assertEqual(result[0]["actual_price"], 170)
        self.assertAlmostEqual(result[0]["actual"], 170 / 150 - 1)
        self.assertEqual(evaluate_fold(times, prices, 99), [])

    def test_final_batch_and_retry_reuse_the_same_calibration_delay(self):
        from unittest.mock import MagicMock
        from short_term_cycles import finish_batch

        for existing, inserted, should_write_due in [(8, 1, True), (9, 0, False)]:
            with self.subTest(existing=existing):
                conn = MagicMock()
                conn.execute.return_value.fetchone.side_effect = [(True,), (90,), (existing,), (True,)]
                conn.execute.return_value.rowcount = inserted
                self.assertTrue(finish_batch(conn, datetime(2026, 12, 2, tzinfo=timezone.utc), 9))
                statements = [call.args[0] for call in conn.execute.call_args_list]
                self.assertEqual(any("interval '60 seconds'" in sql for sql in statements), should_write_due)

    def test_missing_durable_folds_prevent_batch_completion(self):
        from unittest.mock import MagicMock
        from short_term_cycles import finish_batch

        conn = MagicMock()
        conn.execute.return_value.fetchone.side_effect = [(True,), (89,)]
        with self.assertRaisesRegex(RuntimeError, "missing durable folds"):
            finish_batch(conn, datetime(2026, 12, 2, tzinfo=timezone.utc), 9)
        self.assertFalse(any("insert into stock_ml_batch.batches" in call.args[0]
                             for call in conn.execute.call_args_list))
