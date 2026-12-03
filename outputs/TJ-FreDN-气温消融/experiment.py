"""TJ P7 daily-offset ablation. Run with python experiment.py from any directory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / 'work'
RESULT = HERE / 'results'
ALPHAS = (0., .25, .5, .75, 1.)
MODELS = ('calendar', 't2m', 'calendar_t2m', 'intercept')
BANDS = {'D1-D3': slice(0, 3), 'D4-D7': slice(3, 7)}
DAY = np.timedelta64(1, 'D')


def read_inputs():
    opt = WORK / 'tj-opt'
    with np.load(WORK / 'tj/result/predictions.npz') as data:
        meta = pd.DataFrame({k: data[k] for k in ('station', 'source_file', 'target', 'voltage_kv')})
        idx = pd.DatetimeIndex(data['origin_time'])
        y = data['actual'].reshape(-1, 7, 96, len(meta))
        pred = data['fredn'].reshape(y.shape)
    oof_e, oof_dates = [], []
    for path in sorted(opt.glob('oof-*.npz')):
        with np.load(path) as part:
            for key in meta:
                np.testing.assert_array_equal(meta[key], part[key])
            oof_dates.extend(part['origin'])
            oof_e.append((part['prediction'].astype(float) - part['actual']).reshape(-1, 7, 96, len(meta)))
    idx24 = pd.DatetimeIndex(oof_dates)
    with np.load(opt / 'ifs.npz') as wx:
        dates = pd.DatetimeIndex(wx['origin'])
        channels = pd.Index(wx['stations']).get_indexer(meta.station)
        assert dates.is_unique and min(channels) >= 0
        temp = wx['t2m'].reshape(-1, 7, 24, 5).mean(2)[:, :, channels]
        def match(ix):
            rows = dates.get_indexer(ix)
            assert min(rows) >= 0
            return temp[rows]
        t24, t25 = match(idx24), match(idx)
    assert len(idx24) == 172 and len(idx) == 308 and len(meta) == 40
    for ix in (idx24, idx):
        assert ix.is_monotonic_increasing and ix.is_unique
    assert idx24[-1] + pd.Timedelta(days=6) < idx[0]
    assert all(np.isfinite(a).all() for a in [*oof_e, t24, t25, y, pred])
    cfg = json.loads((WORK / 'tj/result/run_config.json').read_text())
    q = meta.voltage_kv.astype(str).map(cfg['Q']).to_numpy()
    excluded = {(s, name) for s,name,*_ in cfg["split"]["excluded_optimization_channel"]}
    active = np.array([(f,n) not in excluded for f,n in zip(meta.source_file, meta.target)])
    return active, meta, q, idx24, np.concatenate(oof_e), t24, idx, y, pred, t25


def decompose(meta, y, pred):
    error = pred.astype(float) - y
    bias = error.mean(2)
    level = (bias**2).mean(0)
    shape = ((error - bias[:, :, None, :])**2).mean((0, 2))
    total = (error**2).mean((0, 2))
    np.testing.assert_allclose(level + shape, total)
    scopes = [('all', 'all', np.ones(len(meta), bool))]
    scopes.extend(('station', s, meta.station.to_numpy() == s) for s in meta.station.unique())
    scopes.extend(('channel', f'{r.station}/{r.target}', np.arange(len(meta)) == j)
                  for j, r in meta.iterrows())
    rows = []
    for kind, name, mask in scopes:
        for lead in range(7):
            a, b, c = [z[lead, mask].mean() for z in (total, level, shape)]
            rows.append(dict(scope=kind, name=name, lead=lead+1, mse=a, level_mse=b, shape_mse=c,
                             level_pct=100*b/a if a else np.nan,
                             oracle_rmse=np.sqrt(c), base_rmse=np.sqrt(a),
                             d7_sse_share_pct=100*total[-1, mask].sum()/total[-1].sum(),
                             growth_level=(level[lead, mask]-level[0, mask]).mean(),
                             growth_shape=(shape[lead, mask]-shape[0, mask]).mean(),
                             growth_contribution_pct=100*(total[lead, mask]-total[0, mask]).sum()/
                             (total[-1]-total[0]).sum()))
    pd.DataFrame(rows).to_csv(RESULT/'decomposition.csv', index=False)
    peaks = []
    for j in np.argsort(-total[-1])[:2]:
        for lead in range(7):
            for window, start, end in [('morning_06_12', 24, 48), ('evening_16_22', 64, 88)]:
                truth = y[:, lead, start:end, j]
                forecast = pred[:, lead, start:end, j]
                shift = (forecast.argmax(1)-truth.argmax(1))*15
                peaks.append(dict(station=meta.station[j], target=meta.target[j], lead=lead+1,
                                  window=window, origins=len(y),
                                  peak_bias=(forecast.max(1)-truth.max(1)).mean(),
                                  peak_mae=np.abs(forecast.max(1)-truth.max(1)).mean(),
                                  time_abs_median_min=np.median(abs(shift)),
                                  time_abs_mean_min=abs(shift).mean()))
    pd.DataFrame(peaks).to_csv(RESULT/'peak_windows.csv', index=False)


def design(index, temp, mode):
    target = pd.DatetimeIndex((index.to_numpy()[:, None] + np.arange(7)*DAY).ravel())
    cols = []
    if 'calendar' in mode:
        phase = 2*np.pi*(target.dayofyear.to_numpy()-1)/365.25
        cols.extend([np.eye(7)[target.dayofweek][:, 1:], np.tile(np.eye(7)[:, 1:], (len(index), 1)),
                     np.sin(phase), np.cos(phase)])
    if 't2m' in mode:
        cols.extend([np.maximum(18-temp.ravel(), 0), np.maximum(temp.ravel()-22, 0)])
    return (np.column_stack(cols) if cols else np.empty((len(target), 0))), target


def daily_offset(train_index, residual, train_temp, index, temp, mode):
    out = np.empty_like(temp, dtype=float)
    for j in range(temp.shape[-1]):
        x, dates = design(train_index, train_temp[:, :, j], mode)
        v, _ = design(index, temp[:, :, j], mode)
        _, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
        w = 1/counts[inverse]
        target = residual[:, :, j].ravel()
        intercept = np.average(target, weights=w)
        if x.shape[1]:
            center = np.average(x, axis=0, weights=w)
            scale = np.sqrt(np.average((x-center)**2, axis=0, weights=w))
            scale[scale < 1e-8] = 1.
            x = (x-center)/scale
            lhs = (x*w[:, None]).T@x + np.eye(x.shape[1])*w.sum()  # previous ridge lambda=1
            beta = np.linalg.solve(lhs, x.T@(w*(target-intercept)))
            out[:, :, j] = (intercept + ((v-center)/scale)@beta).reshape(-1, 7)
        else:
            out[:, :, j] = intercept
    return out


def calibrate(ix, err, temp, active):
    residual = -err.mean(2)
    curves, folds = [], []
    for month in pd.date_range('2024-09-01', '2024-12-01', freq='MS'):
        fit = ix + pd.Timedelta(days=6) < month
        val = (ix >= month) & (ix < month + pd.offsets.MonthBegin(1))
        folds.append(dict(month=str(month.date()), train_origins=int(fit.sum()),
                          last_train_target=str((ix[fit][-1]+pd.Timedelta(days=6)).date()),
                          validation_origins=int(val.sum())))
        for mode in MODELS:
            shift = daily_offset(ix[fit], residual[fit], temp[fit], ix[val], temp[val], mode)
            shift[:, :, ~active] = 0.
            for band, sl in BANDS.items():
                for alpha in ALPHAS:
                    mae = np.abs(err[val][:, sl] + alpha*shift[:, sl, None]).mean()
                    curves.append((mode, band, month.month, val.sum(), alpha, mae))
    curve = pd.DataFrame(curves, columns=['model','band','month','origins','alpha','MAE'])
    curve.to_csv(RESULT/'validation_grid.csv', index=False)
    pd.DataFrame(folds).to_csv(RESULT/'folds.csv', index=False)
    selected = {}
    for (mode, band), sub in curve.groupby(['model','band']):
        scores = [(np.average(g.MAE, weights=g.origins), a) for a,g in sub.groupby('alpha')]
        selected[mode, band] = min(scores)[1]
    return selected


def evaluate(ix, meta, q, temp, error, offsets):
    reg = {'all': np.ones_like(temp, bool), 'lt18': temp<18,
           '18to22': (temp>=18)&(temp<=22), 'gt22': temp>22}
    rows, by_origin = [], {}
    for model, offset in offsets.items():
        err = error + offset[:, :, None, :]
        mse = (err**2).mean(2)
        acc, mae = 100*(1-np.sqrt(mse)/q), np.abs(err).mean(2)
        by_origin[model] = np.stack([acc, mae, mse], axis=-1)
        for lead in range(7):
            groups = [('overall','all',reg['all'][:,lead])]
            groups += [('regime',k,mask[:,lead]) for k,mask in reg.items() if k!='all']
            groups += [('origin_month',str(month),reg['all'][:,lead] & (ix.month==month)[:,None])
                       for month in sorted(set(ix.month))]
            groups += [('station',s,reg['all'][:,lead] & (meta.station.to_numpy()==s))
                       for s in meta.station.unique()]
            for group, key, mask in groups:
                if mask.any():
                    rows.append((model, lead+1, group, key, mask.any(1).sum(), mask.sum(),
                                 acc[:,lead][mask].mean(), mae[:,lead][mask].mean(),
                                 np.sqrt(mse[:,lead][mask].mean())))
    metrics = pd.DataFrame(rows, columns=['model','lead','group','key','origins','channel_days','A','MAE','RMSE'])
    metrics.to_csv(RESULT/'metrics.csv', index=False)
    # Coverage by origin month and the forecast daily mean at the channel's station.
    cover = [(month, d+1, key, int(m.any(1).sum()), int(m.sum()))
             for month in sorted(set(ix.month)) for d in range(7) for key, mask in reg.items()
             for m in [mask[:,d] & (ix.month==month)[:,None]]]
    pd.DataFrame(cover,columns=['origin_month','lead','regime','origins','channel_days']).to_csv(
        RESULT/'coverage.csv',index=False)
    pos = (ix-ix[0]).days.to_numpy()
    span = pos[-1]+1
    comparisons = [('t2m','base'),('t2m','intercept'),('calendar_t2m','calendar'),
                   ('t2m_scaled','base'),('calendar_t2m_scaled','calendar_scaled')]
    ci = []
    for block in (14,28):
        rng = np.random.default_rng(2025)
        starts = rng.integers(span-block+1,size=(5000,int(np.ceil(span/block))))
        draws = (starts[:,:,None]+np.arange(block)).reshape(5000,-1)[:,:span]
        counts = np.stack([np.bincount(row,minlength=span)[pos] for row in draws])
        for d in range(7):
            for regime, mask3 in reg.items():
                mask = mask3[:,d]
                den = counts@mask.sum(1)
                ok = den>0
                if ok.sum()<4750 or mask.any(1).sum()<15:
                    continue
                def boot(model):
                    vals = by_origin[model][:,d]
                    per = (vals*mask[:,:,None]).sum(1)
                    draws = (counts[ok]@per)/den[ok,None]
                    point = per.sum(0)/mask.sum()
                    draws[:,2] = np.sqrt(draws[:,2])
                    point[2] = np.sqrt(point[2])
                    return point, draws
                cache = {model: boot(model) for model in {m for pair in comparisons for m in pair}
                         if model in offsets}
                for left,right in comparisons:
                    delta = cache[left][0]-cache[right][0]
                    interval = np.quantile(cache[left][1]-cache[right][1],[.025,.975],axis=0)
                    for k,metric in enumerate(('A','MAE','RMSE')):
                        ci.append((left,right,d+1,regime,metric,block,int(ok.sum()),delta[k],*interval[:,k]))
    pd.DataFrame(ci,columns=['model','reference','lead','regime','metric','block','draws','delta','lo','hi']).to_csv(
        RESULT/'paired_ci.csv',index=False)


def main():
    RESULT.mkdir(exist_ok=True)
    active,meta,q,ix24,e24,t24,ix,y,pred,t = read_inputs()
    decompose(meta,y,pred)
    selected = calibrate(ix24,e24,t24,active)
    offsets = {'base':np.zeros_like(t)}
    for mode in MODELS:
        raw = daily_offset(ix24,-e24.mean(2),t24,ix,t,mode)
        raw[:, :, ~active] = 0.
        offsets[mode] = raw
        scaled = raw.copy()
        for band,sl in BANDS.items():
            scaled[:,sl] *= selected[mode,band]
        offsets[mode+'_scaled'] = scaled
    with np.load(WORK/'tj-opt/daily_corrections.npz') as old:
        np.testing.assert_array_equal(ix.to_numpy(),old['origin'])
        for key in ('calendar','calendar_t2m'):
            np.testing.assert_allclose(offsets[key],old[key],rtol=1e-5,atol=2e-6)
    np.savez_compressed(RESULT/'offsets.npz',origin=ix.to_numpy(),**{k:meta[k].to_numpy(dtype=str) for k in meta},
                        **offsets)
    pd.DataFrame([(k,b,a) for (k,b),a in selected.items()],columns=['model','band','alpha']).to_csv(
        RESULT/'alpha.csv',index=False)
    evaluate(ix,meta,q,t,pred.astype(float)-y,offsets)
    print('Verified previous corrections and MSE identity. Wrote results to',RESULT)


if __name__ == '__main__':
    main()
