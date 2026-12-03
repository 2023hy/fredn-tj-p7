from pathlib import Path
import numpy as np
import pandas as pd

root = Path('work/tj/result')
metrics = pd.read_csv(root/'metrics.csv')
print(metrics.query("scope=='all40'").round(6).to_string(index=False))
print(metrics.query("scope!='all40' and lead_day in [1,7]").round(6).to_string(index=False))
with np.load(root/'predictions.npz') as archive:
    origins = archive['origin_time'].astype('datetime64[D]')
    voltage = archive['voltage_kv']
    actual = archive['actual'].astype('float64')
    q = np.where(voltage == 10, 6.160484653333333, 14.275194833333334)
    pos = (origins - origins[0]).astype(int)
    calendar = pos[-1] + 1
    summary = []
    for name in ['fredn','historical_t2m','weekly_repeat']:
        err = (archive[name].astype('float64') - actual).reshape(-1,7,96,40)
        mse_ch = (err**2).mean(2)
        A = 100*(1-np.sqrt(mse_ch)/q).mean(2)
        mae = np.abs(err).mean((2,3))
        mse = mse_ch.mean(2)
        stats = np.stack([A,mae,mse],axis=-1)
        summary.append(stats)
        reported = metrics.query('scope=="all40" and method==@alias') if False else None
names = ['FreDN','FreDN+historical_t2m','weekly_repeat']
s = np.stack(summary,axis=1)
means = s.mean(0)
means[...,2] = np.sqrt(means[...,2])
for i,name in enumerate(names):
    ref = metrics[(metrics.method==name) & (metrics.scope=='all40')].sort_values('lead_day')
    np.testing.assert_allclose(means[i],ref[['A_percent','MAE','pooled_RMSE']].to_numpy(),atol=1e-5)

# Resample non-circular blocks of calendar days, including gaps, with all
# methods, channels and leads traveling together. Each estimate weights
# the supported origins by their resampled multiplicities.
for length in [14,28]:
    rng = np.random.default_rng(2025)
    starts = rng.integers(0,calendar-length+1,(5000,int(np.ceil(calendar/length))))
    sampled=(starts[:,:,None]+np.arange(length)).reshape(5000,-1)[:,:calendar]
    counts = np.stack([np.bincount(row,minlength=calendar)[pos] for row in sampled])
    weighted = (counts @ s.reshape(len(s),-1)) / counts.sum(1,keepdims=True)
    stats = weighted.reshape(-1,3,7,3)
    stats[...,2]=np.sqrt(stats[...,2])
    for i,j in [(0,2),(1,0)]:
        for lead in [1,7]:
            point=means[i,lead-1]-means[j,lead-1]
            ci=np.quantile(stats[:,i,lead-1]-stats[:,j,lead-1],[.025,.975],axis=0)
            print(length,names[i],'-',names[j],lead,'point',np.round(point,6),'bounds',np.round(ci,6).tolist())
