import json
import threading
import time
import unittest
import numpy as np
from realtime_model import (COMBINATIONS, feature_matrix, train_range, calibrate,
                            make_result, infer, baseline_forecast, analyze_drawdown_recovery, analyze_price_scenarios)
from realtime_store import merge_prices
from realtime import Project, cached_result
from datetime import datetime,timezone


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(21)
        self.t=np.arange(10000,dtype=np.int64)
        self.p=100*np.exp(np.cumsum(rng.normal(0,.0003,len(self.t))))

    def test_all_selectors_covered_without_duplicates(self):
        self.assertEqual(len(COMBINATIONS),68)
        self.assertEqual(len(set(COMBINATIONS)),68)
        self.assertEqual(sum(s=='short' for s,_,_ in COMBINATIONS),36)
        self.assertEqual(sum(s=='long' for s,_,_ in COMBINATIONS),32)
        self.assertEqual({r for s,r,_ in COMBINATIONS if s=='short'}, {720,1080,1440,4320,10080,43200})

    def test_feature_causality_and_short_ranges(self):
        origins=np.arange(100,800,15)
        x,valid=feature_matrix(self.t,self.p,origins,15)
        changed=self.p.copy();changed[801:]*=100
        x2,valid2=feature_matrix(self.t,changed,origins,15)
        np.testing.assert_allclose(x,x2)
        self.assertTrue(valid.all());np.testing.assert_array_equal(valid,valid2)

    def test_gap_and_insufficient_history(self):
        t=np.delete(self.t,np.arange(900,1000));p=np.delete(self.p,np.arange(900,1000))
        _,valid=feature_matrix(t,p,[999,1000],120)
        self.assertFalse(valid.any())
        models=train_range(self.t,self.p,'long',259200,[40320])
        self.assertEqual(models[40320]['status'],'insufficient_history')

    def test_purged_model_serialization(self):
        rng=np.random.default_rng(22)
        times=np.arange(100000,dtype=np.int64)
        prices=100*np.exp(np.cumsum(rng.normal(0,.0003,len(times))))
        models=train_range(times,prices,'short',60,[60,1440])
        for model in models.values():
            self.assertEqual(model['status'],'ready')
            m=model['metrics']
            self.assertLess(m['last_training_target'],m['first_validation_origin'])
            x,valid=feature_matrix(times,prices,[99999],60)
            clone=json.loads(json.dumps(model))
            np.testing.assert_allclose(infer(clone['parameters'],x),infer(model['parameters'],x))
            result=make_result(clone,None,x[0],valid[0])
            self.assertEqual(result['status'],'ready')

    def test_baseline_forecast_works_without_a_trained_model(self):
        result=baseline_forecast(self.t,self.p,9999,1000,60)
        self.assertEqual(result['status'],'ready')
        self.assertEqual(result['signal'],'Wait')
        self.assertEqual(result['forecast_method'],'unvalidated_linear_trend')
        self.assertIsNone(result['validation'])
        self.assertTrue(np.isfinite(result['predicted_return']))
        self.assertGreaterEqual(result['error_q90'],.003)

    def test_baseline_requires_its_own_complete_input_window(self):
        t=np.delete(self.t,np.arange(9500,9600))
        p=np.delete(self.p,np.arange(9500,9600))
        result=baseline_forecast(t,p,9999,1000,60)
        self.assertEqual(result['status'],'insufficient_history')

    def test_calibration_requires_matured_sample_count_and_improvement(self):
        self.assertFalse(calibrate([(0.1,0.01)]*19)['active'])
        rows=[(.01+i*.001,(.01+i*.001)*.2) for i in range(40)]
        cal=calibrate(rows)
        self.assertTrue(cal['active']);self.assertLess(cal['scale'],1)
        self.assertGreaterEqual(cal['scale'],0)

    def test_failed_validation_never_produces_action(self):
        m=train_range(self.t,self.p,'short',60,[60])[60]
        m['metrics']['approved']=False
        x,valid=feature_matrix(self.t,self.p,[9999],60)
        self.assertEqual(make_result(m,None,x[0],valid[0])['signal'],'Wait')
        self.assertEqual(make_result(m,None,x[0],False)['status'],'insufficient_history')

    def test_stale_and_wrong_combination_cannot_reuse_forecast(self):
        p=Project(1,'unused')
        p.owner=True
        key=(2,'short',10080,1440)
        p.latest[key]=dict(status='ready',signal='Buy',origin_minute=int(time.time()//60),computed_at=time.time())
        self.assertEqual(cached_result({1:p},key)['signal'],'Buy')
        self.assertNotEqual(cached_result({1:p},(2,'short',60,1440)).get('signal'),'Buy')
        p.latest[key]['origin_minute']-=4
        self.assertEqual(cached_result({1:p},key)['status'],'stale')

    def test_backfill_merge_does_not_overwrite_live(self):
        old=(np.array([2,3]),np.array([100.,101.]))
        rows=[(datetime.fromtimestamp(60,timezone.utc),99),
              (datetime.fromtimestamp(120,timezone.utc),999)]
        t,p=merge_prices(old,rows,0)
        np.testing.assert_array_equal(t,[1,2,3]);np.testing.assert_allclose(p,[99,100,101])

    def test_drawdown_recovery_uses_matured_seven_day_outcomes_net_of_fee(self):
        times=np.arange(67*24+1,dtype=np.int64)*60
        prices=np.full(len(times),100.,dtype=float)
        prices[40*24]=97.
        result=analyze_drawdown_recovery(times,prices)
        self.assertIsNotNone(result)
        two=next(row for row in result['thresholds'] if row['threshold']==2)
        self.assertEqual(two['events'],1)
        self.assertEqual(two['win_rate'],1.)
        self.assertAlmostEqual(two['mean_net'],100*.9985/(97*1.0005)-1)
        self.assertFalse(two['qualified'])  # One historical example is not enough.
        self.assertEqual(result['current_drawdown'],0.)
        self.assertEqual([r['threshold'] for r in result['thresholds']], [2,3,4,5,6,8,10,12,15])

    def test_price_scenarios_sum_to_one_and_flag_extended_weakness(self):
        times=np.arange(40*24+1,dtype=np.int64)*60
        prices=np.linspace(90,100,len(times))
        # Last day rolls over while remaining near the 30-day high.
        prices[-24:]=np.linspace(100,99.5,24)
        result=analyze_price_scenarios(times,prices,.002,.01,30,7)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(sum(result['probabilities'].values()),1.,places=8)
        self.assertEqual(result['reversal_risk'],'elevated')

if __name__=='__main__':
    unittest.main()
