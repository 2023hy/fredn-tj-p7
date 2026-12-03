"""Train the three matched shape heads on 2024 OOF data and run the TJ 2025 backtest."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hourly_shape import (ALPHAS, FEATURE_COUNTS, FEATURE_NAMES, RIDGE, SLICES, ShapeCorrector,
                          daily_center, feature_matrix, fit_coefficients)
from tj_hourly_inputs import PROJECT, WORK, read_data, digest
from evaluate_hourly import FOCUS, METHODS, peak_metrics, per_origin_stats, summarize, channel_ids

RESULT = PROJECT/'results'


def target_day_weights(dates):
    days = dates.to_numpy()[:,None] + np.arange(7).astype('timedelta64[D]')
    _, inverse, repeats = np.unique(days.ravel(),return_inverse=True,return_counts=True)
    return (1/repeats[inverse]).reshape(days.shape)


def fit_calibrator(cal, meta, active, station_map, weather_stations):
    """This training entry point has no 2025 arguments."""
    assert cal.dates[-1]+pd.Timedelta(days=6)<pd.Timestamp('2025-01-01')
    splits, records = [], []
    for start in pd.date_range('2024-09-01','2024-12-01',freq='MS'):
        fit = (cal.dates + pd.Timedelta(days=6)) < start
        val = (cal.dates>=start) & (cal.dates < start+pd.offsets.MonthBegin(1))
        assert (cal.dates[fit][-1]+pd.Timedelta(days=6)) < cal.dates[val][0]
        splits.append((fit,val,target_day_weights(cal.dates[fit])))
        records.append(dict(month=start.strftime('%Y-%m'),train_origins=fit.sum(),
                            train_last_target=cal.dates[fit][-1]+pd.Timedelta(days=6),
                            validation_first=cal.dates[val][0],validation_last=cal.dates[val][-1],
                            validation_origins=val.sum()))
    weights = {name:np.zeros((len(meta),k)) for name,k in FEATURE_COUNTS.items()}
    full_weights = target_day_weights(cal.dates)
    # Aggregate absolute errors across channels; each array is (fold, band, shrinkage).
    loss = {k:np.zeros((len(splits),len(SLICES),len(ALPHAS))) for k in FEATURE_COUNTS}
    for j in range(len(meta)):
        err = cal.base[...,j].astype(float)-cal.actual[...,j]
        target = -daily_center(err)
        x = feature_matrix(cal.base[...,j],cal.history[...,j],cal.weather[...,station_map[j]],len(FEATURE_NAMES))
        for name,k in FEATURE_COUNTS.items():
            model_x = x[...,:k]
            if active[j]:
                weights[name][j] = fit_coefficients(model_x,target,full_weights)
            for fold,(fit,val,w) in enumerate(splits):
                if active[j]:
                    beta = fit_coefficients(model_x[fit],target[fit],w)
                    shift = daily_center(model_x[val] @ beta)
                else:
                    shift = np.zeros_like(err[val])
                val_err = err[val]
                for band,sl in enumerate(SLICES.values()):
                    for a,strength in enumerate(ALPHAS):
                        loss[name][fold,band,a] += np.abs(val_err[:,sl]+strength*shift[:,sl]).sum()
    grid = []
    for name in FEATURE_COUNTS:
        for f,(_,val,_) in enumerate(splits):
            for b,(band,sl) in enumerate(SLICES.items()):
                n = int(val.sum()*len(range(7)[sl])*96*len(meta))
                for a,strength in enumerate(ALPHAS):
                    grid.append(dict(model=name,month=records[f]['month'],band=band,alpha=strength,
                                     origins=int(val.sum()),points=n,MAE=loss[name][f,b,a]/n))
    grid = pd.DataFrame(grid)
    alpha = np.empty(7)
    for band,sl in SLICES.items():
        ctrl = grid.query("model=='shape' and band==@band")
        choices = [(np.average(g.MAE,weights=g.points),a) for a,g in ctrl.groupby('alpha')]
        alpha[sl] = min(choices)[1]  # shared across arms; ties fall back to the smaller scale
    model = ShapeCorrector(weights,alpha,station_map,weather_stations,
                           meta.source_file.to_numpy(dtype=str),meta.target.to_numpy(dtype=str))
    return model,grid,pd.DataFrame(records)


def forecast_all(corrector, test):
    n,_,_,c = test.base.shape
    base = test.base.reshape(n,672,c)
    hist = test.history.reshape(n,672,c)
    hourly = test.weather.reshape(n,168,-1)
    pred = {'base':test.base}
    for name in FEATURE_COUNTS:
        corrected = corrector.predict(base,hist,None if name=='shape' else hourly,model=name)
        pred[name] = corrected.reshape(test.base.shape).astype(np.float32)
    return pred


def audit_results(test, meta, active, model, predictions, metrics, peaks):
    base = predictions['base'].astype(float)
    daily_means = base.mean(2)
    largest_drift = 0.
    for name,p in predictions.items():
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(p[...,~active],test.base[...,~active])
        drift = np.abs(p.mean(2,dtype=np.float64)-daily_means).max()
        assert drift<2e-6, (name,drift)
        largest_drift = max(largest_drift, drift)
    # Repeat inference without targets. Permute the hours *within each day*, preserving daily means.
    n,_,_,c = test.base[:6].shape
    x = test.base[:n].reshape(n,672,c)
    h = test.history[:n].reshape(n,672,c)
    t_original = test.weather[:n]
    t_rotated = np.roll(t_original,6,axis=2).reshape(n,168,-1)
    sensitivity = {}
    for name in FEATURE_COUNTS:
        p = model.predict(x,h,t_original.reshape(n,168,-1),model=name)
        np.testing.assert_array_equal(p.astype(np.float32), predictions[name][:n].reshape(n,672,c))
        other = model.predict(x,h,t_rotated,model=name)
        sensitivity[name] = float(np.abs(p-other).max())
    assert sensitivity['shape'] < 1e-10 and sensitivity['shape_daily_t2m'] < 1e-10
    if model.alpha.any():
        assert sensitivity['shape_hourly_t2m'] > 1e-8
    orig = pd.read_csv(WORK/'tj/result/metrics.csv').query("method=='FreDN' and scope=='all40'").sort_values('lead_day')
    ours = metrics.query("model=='base' and scope=='all40' and group=='overall'").sort_values('lead')
    np.testing.assert_allclose(ours[['A','MAE','RMSE']],orig[['A_percent','MAE','pooled_RMSE']],atol=1e-5,rtol=0)
    # Compare previous D7 peak diagnostics for both sites if that experiment is present.
    prior_path = PROJECT.parent/'TJ-FreDN-气温消融/results/peak_windows.csv'
    if prior_path.exists():
        old = pd.read_csv(prior_path)
        old['scope'] = [s+'/'+t.split('负荷')[0] for s,t in zip(old.station,old.target)]
        old['window'] = old.window.map({'morning_06_12':'06-12','evening_16_22':'16-22'})
        ids = ['scope','lead','window']
        same = peaks.query("model=='base'").merge(old,on=ids,validate='one_to_one')
        assert len(same)==2*7*2
        np.testing.assert_allclose(same.peak_MAE, same.peak_mae, atol=2e-6,rtol=0)
        np.testing.assert_allclose(same.peak_time_abs_mean_min, same.time_abs_mean_min, atol=1e-9)
    return {'max_daily_mean_drift_after_float32_save':float(largest_drift),
            'six_origin_6h_rotation_max_forecast_change':sensitivity}


def run_study(out=RESULT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cal,test,meta,q,active,stations,weather_names,audit = read_data()
    print(f'已按原始逐时记录核对 {len(audit)} 个 IFS 批次，{len(weather_names)} 站 / 批，168 小时 / 站。', flush=True)
    model,grid,folds = fit_calibrator(cal,meta,active,stations,weather_names)
    print('无气温组在 2024 年选定的两档强度:',model.alpha[[0,6]],flush=True)
    model.save(out/'shape_weights.npz')
    saved = ShapeCorrector.load(out/'shape_weights.npz')
    forecasts = forecast_all(saved,test)
    stats = per_origin_stats(test,forecasts,q)
    metrics,ci = summarize(test,stats,meta,stations)
    peaks = peak_metrics(test,forecasts,channel_ids(meta))
    checks = audit_results(test,meta,active,saved,forecasts,metrics,peaks)
    audit.to_csv(out/'weather_alignment.csv',index=False)
    grid.to_csv(out/'validation_grid.csv',index=False)
    folds.to_csv(out/'validation_folds.csv',index=False)
    metrics.to_csv(out/'metrics.csv',index=False)
    ci.to_csv(out/'paired_intervals.csv',index=False)
    peaks.to_csv(out/'peak_windows.csv',index=False)
    meta.assign(Q=q,active=active,weather_station_index=stations).to_csv(out/'channels.csv',index=False)
    archive = out/'forecasts_2025.npz'
    np.savez_compressed(archive,origin_time=test.dates.to_numpy(),actual=test.actual,
                        station=meta.station.to_numpy(dtype=str),source_file=saved.source_file,
                        target=saved.target,voltage_kv=meta.voltage_kv.to_numpy(),lead_step=np.arange(1,673),
                        weather_stations=weather_names,forecast_t2m_C=test.weather,**forecasts)
    with np.load(archive) as check:
        for k in (*METHODS,'actual'):
            np.testing.assert_array_equal(check[k],test.actual if k=='actual' else forecasts[k])
    paths = [WORK/'tj/result'/k for k in ('predictions.npz','run_config.json')]
    paths += [WORK/'tj-opt'/k for k in ('oof-2024-07-01.npz','oof-2024-10-01.npz','ifs.npz','ifs-manifest.json')]
    cfg = dict(
        scope='Frozen FreDN, 2025 matched exploratory evaluation; two channels identified in prior 2025 analysis',
        primary={'lead':'D7','focus':list(FOCUS),'metric':'pooled within-day shape RMSE; also TJ A, MAE and pooled RMSE',
                 'contrasts':['shape vs base','shape_hourly_t2m vs shape','shape_hourly_t2m vs shape_daily_t2m']},
        calibrate={'origins':len(cal.dates),'first':str(cal.dates.min().date()),'last':str(cal.dates.max().date()),
                   'ridge_lambda':RIDGE,'weight':'inverse target-date multiplicity within fit',
                   'alpha_grid':ALPHAS,'criterion':'no-weather shape head, 2024 rolling pooled all40 MAE; tie -> lower alpha',
                   'alpha_common_by_lead':saved.alpha.tolist(),'refit':'all 172 OOF origins'},
        backtest={'origins':len(test.dates),'first':str(test.dates.min().date()),'last':str(test.dates.max().date()),
                  'channels':len(meta),'scored':40,'optimized':int(active.sum()),'Q_by_voltage':dict(zip(meta.voltage_kv.astype(str),q))},
        features={k:list(FEATURE_NAMES[:v]) for k,v in FEATURE_COUNTS.items()},
        weather={'source':'archived ECMWF IFS (Open-Meteo single runs), local cache only','timezone_load':'Asia/Shanghai',
                 'run':'00 UTC previous calendar day, initialized 16h before local midnight',
                 'availability':'scheduled availability proxy only; no historical receipt log',
                 'target_hours':'16..183 hours from model initialization (inclusive)',
                 'mapping':'each forecast hour repeated at :00/:15/:30/:45 of that Beijing hour',
                 'units':'degree Celsius'},
        scoring={'origin_axis':'Beijing midnight','window':'7 days × 96 quarter-hours','error_units':'original load units',
                 'peak_windows':'[06:00,12:00) and [16:00,22:00), first maximum on ties',
                 'intervals':'5000 paired moving calendar-block bootstrap draws, seed 2025, 14/28 days; pointwise, no multiplicity adjustment',
                 'conditioned_intervals':'omit CI if <15 origin days or <4750 nonempty draws; all point estimates retained'},
        input_sha256={str(p.relative_to(WORK)):digest(p) for p in paths},
        code_sha256={p.name:digest(p) for p in sorted(PROJECT.glob('*.py'))},checks=checks)
    (out/'run_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    print(f'已验证预测重读、日均守恒、气温时序敏感性和原基线。总用时 {time.monotonic()-start:.1f} 秒。',flush=True)
    return out


if __name__=='__main__':
    run_study()
