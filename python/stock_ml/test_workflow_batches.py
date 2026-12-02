import unittest

from actions_runner import stock_assignments


class WorkflowBatchTests(unittest.TestCase):
    def test_prediction_batches_cover_every_stock_once(self):
        config = {str(i): f"shard-{i}" for i in range(1, 19)}
        batches = [stock_assignments(first, min(first + 5, 35), config)
                   for first in range(1, 36, 6)]
        self.assertEqual([len(batch) for batch in batches], [6, 6, 6, 6, 6, 5])
        self.assertEqual([stock for batch in batches for stock, _, _ in batch],
                         list(range(1, 36)))
        self.assertEqual(batches[-1][-1], (35, 18, "shard-18"))

    def test_missing_shard_fails_before_running_workers(self):
        with self.assertRaisesRegex(ValueError, "Missing connection for project 2"):
            stock_assignments(1, 6, {"1": "shard-1"})
