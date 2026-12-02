"""Synthetic CPU benchmark. Excludes network, database writes and hosting contention."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import json
import time
import numpy as np
from realtime_model import (COMBINATIONS,SHORT_RANGES,LONG_RANGES,SHORT_HORIZONS,
                            LONG_HORIZONS,feature_matrix,prepare_series,train_range,make_result)

rng=np.random.default_rng(42)
times=np.arange(259200,dtype=np.int64)
prices=100*np.exp(np.cumsum(rng.normal(0,.00005,len(times))))
start=time.perf_counter()
models={}
for style,ranges,horizons in [('short',SHORT_RANGES,SHORT_HORIZONS),('long',LONG_RANGES,LONG_HORIZONS)]:
    for window in ranges:
        for horizon,model in train_range(times,prices,style,window,horizons).items():
            models[(style,window,horizon)]=model
train_seconds=time.perf_counter()-start
latencies=[]
for _ in range(3):
    start=time.perf_counter()
    for stock in range(35):
        features={}
        prepared=prepare_series(times,prices)
        for style,window,horizon in COMBINATIONS:
            if window not in features:
                x,valid=feature_matrix(times,prices,[times[-1]],window,prepared)
                features[window]=(x[0],bool(valid[0]))
            x,valid=features[window]
            make_result(models[(style,window,horizon)],None,x,valid)
    latencies.append(time.perf_counter()-start)
print(json.dumps(dict(synthetic=True,stocks=35,combinations=35*len(COMBINATIONS),
    history_days=180,one_stock_training_seconds=train_seconds,
    warm_all_stocks_inference_seconds=latencies,
    note='CPU only; not an end-to-end latency guarantee'),indent=2))
