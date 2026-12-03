"""Paired end-to-end and within-day shape metrics on the original TJ cohort."""
import numpy as np
import pandas as pd

from hourly_shape import daily_center

FOCUS = ('xmjz/35kV.311', 'tjz/35kV.316')
METHODS = ('base','shape','shape_daily_t2m','shape_hourly_t2m')
COMPARISONS = (
    ('shape','base'), ('shape_daily_t2m','shape'), ('shape_hourly_t2m','shape'),
    ('shape_hourly_t2m','shape_daily_t2m'), ('shape_hourly_t2m','base'))
METRICS = ('A','MAE','RMSE','shape_RMSE','level_MSE')


def channel_ids(meta):
    return np.array([f"{s}/{t.split('负荷')[0]}" for s,t in zip(meta.station,meta.target)])


def peak_metrics(test, forecasts, ids):
    rows = []
    for bus in FOCUS:
        j, = np.flatnonzero(ids == bus)
        for window, begin, end in [('06-12',24,48),('16-22',64,88)]:
            truth = test.actual[:,:,begin:end,j].astype(float)
            for model,forecast in forecasts.items():
                curve = forecast[:,:,begin:end,j]
                err = curve.max(2) - truth.max(2)
                minutes = (curve.argmax(2) - truth.argmax(2))*15
                for d in range(7):
                    rows.append(dict(model=model,scope=bus,lead=d+1,window=window,
                                     origins=len(truth),peak_MAE=np.abs(err[:,d]).mean(),
                                     peak_bias=err[:,d].mean(),peak_time_abs_mean_min=np.abs(minutes[:,d]).mean(),
                                     peak_time_abs_median_min=np.median(np.abs(minutes[:,d]))))
    return pd.DataFrame(rows)


def per_origin_stats(test, forecasts, q):
    methods = []
    for model in METHODS:
        err = forecasts[model].astype(np.float64)-test.actual
        bias = err.mean(2)
        mse = np.square(err).mean(2)
        shape_mse = np.square(daily_center(err)).mean(2)
        np.testing.assert_allclose(mse, shape_mse + bias**2, atol=1e-12)
        methods.append(np.stack([100*(1-np.sqrt(mse)/q), np.abs(err).mean(2),
                                 mse, shape_mse, bias**2], axis=-1))
    return np.stack(methods, axis=3)  # origin, lead, channel, model, metric


def pooled(sums, denom):
    result = sums / denom
    result[...,2:4] = np.sqrt(result[...,2:4])  # pooled RMSE and pooled shape RMSE
    return result


def calendar_block_counts(dates, days, draws=5000):
    pos = (dates - dates[0]).days.to_numpy()
    span = pos[-1]+1
    rng = np.random.default_rng(2025)
    starts = rng.integers(0,span-days+1,(draws,int(np.ceil(span/days))))
    calendar = (starts[:,:,None]+np.arange(days)).reshape(draws,-1)[:,:span]
    return np.stack([np.bincount(sample,minlength=span)[pos] for sample in calendar]).astype(float)


def summarize(test, stats, meta, station_map):
    ids = channel_ids(meta)
    assert all(np.count_nonzero(ids==bus) == 1 for bus in FOCUS)
    groups = {'all40':np.ones(len(ids),bool), 'focus2':np.isin(ids,FOCUS)}
    groups.update({f'{k}kV':meta.voltage_kv.to_numpy()==k for k in (10,35)})
    groups.update({s:meta.station.to_numpy()==s for s in meta.station.unique()})
    groups.update({c:ids==c for c in ids})
    key_groups = ('all40','focus2', *FOCUS)
    blocks = {d:calendar_block_counts(test.dates,d) for d in (14,28)}
    temps = test.weather.mean(2)[:,: ,station_map]
    rows, intervals = [], []

    def add(mask, scope, lead, grouping, key, with_ci):
        counts = mask.sum(1)
        n = counts.sum()
        if not n:
            return
        totals = (stats[:,lead] * mask[:,:,None,None]).sum(1)
        estimate = pooled(totals.sum(0),n)
        common = dict(scope=scope,lead=lead+1,group=grouping,key=key,
                      origins=int((counts>0).sum()),channel_days=int(n))
        for m, name in enumerate(METHODS):
            rows.append(dict(**common,model=name,**dict(zip(METRICS,estimate[m]))))
        if not with_ci:
            return
        for length, freq in blocks.items():
            denom = freq @ counts
            valid = denom>0
            if common['origins']<15 or valid.sum()<4750:
                continue
            boot = (freq[valid] @ totals.reshape(len(counts),-1)).reshape(-1,len(METHODS),len(METRICS))
            boot = pooled(boot,denom[valid,None,None])
            for model, ref in COMPARISONS:
                i, j = METHODS.index(model), METHODS.index(ref)
                # level_MSE is invariant by construction and is audited separately.
                limits = np.quantile(boot[:,i,:4]-boot[:,j,:4],[.025,.975],axis=0)
                for k,name in enumerate(METRICS[:4]):
                    intervals.append(dict(**common,model=model,reference=ref,metric=name,
                                          block_days=length,draws=int(valid.sum()),
                                          delta=estimate[i,k]-estimate[j,k],
                                          low95=limits[0,k],high95=limits[1,k]))

    for d in range(7):
        for scope, channel_mask in groups.items():
            mask = np.broadcast_to(channel_mask, (len(test.dates),len(meta)))
            add(mask,scope,d,'overall','all',scope in key_groups)
            if d==6 and scope in key_groups:
                t = temps[:,d]
                for key, regime in [('lt18',t<18),('18to22',(t>=18)&(t<=22)),('gt22',t>22)]:
                    add(mask&regime,scope,d,'temperature',key,True)
                for month in range(1,13):
                    add(mask & (test.dates.month==month)[:,None],scope,d,'origin_month',str(month),False)
    return pd.DataFrame(rows), pd.DataFrame(intervals)
