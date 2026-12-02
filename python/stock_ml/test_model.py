import unittest
import numpy as np
from model import features, fit_model, predict, signal, Fit


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.times = np.arange(0, 1600 * 15, 15)
        self.prices = 100 * np.exp(np.cumsum(rng.normal(0, .001, 1600)))

    def test_features_do_not_change_with_future_prices(self):
        t, x = features(self.times, self.prices, 60)
        changed = self.prices.copy()
        changed[900:] *= 2
        t2, x2 = features(self.times, changed, 60)
        np.testing.assert_array_equal(t, t2)
        np.testing.assert_allclose(x[t < self.times[900]], x2[t2 < self.times[900]])

    def test_missing_prices_are_not_filled(self):
        t, _ = features(np.delete(self.times, 500), np.delete(self.prices, 500), 60)
        self.assertFalse(any(v in t for v in self.times[500:505]))

    def test_purged_validation_and_json_parameters(self):
        result = fit_model(self.times, self.prices, 60, 60)
        self.assertLess(result.metrics['last_training_target_minute'],
                        result.metrics['first_validation_minute'])
        _, x = features(self.times, self.prices, 60)
        self.assertAlmostEqual(predict(result.parameters, x[-1]), result.prediction)
        self.assertTrue(np.isfinite(result.uncertainty))

    def test_latest_gap_blocks_forecast(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            fit_model(np.delete(self.times, -2), np.delete(self.prices, -2), 60, 60)

    def test_bad_inputs_rejected(self):
        for prices in ([100, float('nan')], [100, 0]):
            with self.assertRaises(ValueError):
                features([0, 15], prices, 60)
        with self.assertRaises(ValueError):
            fit_model(self.times, self.prices, 60, 16)

    def test_uncertainty_and_validation_gate_signals(self):
        self.assertEqual(signal(Fit({}, {}, .1, .001, False)), 'Wait')
        self.assertEqual(signal(Fit({}, {}, .01, .02, True)), 'Wait')
        self.assertEqual(signal(Fit({}, {}, .02, .005, True)), 'Buy')
        self.assertEqual(signal(Fit({}, {}, -.02, .005, True)), 'Sell')

    def test_insufficient_data_is_explicit(self):
        with self.assertRaisesRegex(ValueError, '500'):
            fit_model(self.times[:100], self.prices[:100], 60, 60)


if __name__ == '__main__':
    unittest.main()
