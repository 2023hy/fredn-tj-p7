from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

WORK=Path(__file__).resolve().parent
OUT=WORK/'tables'
OUT.mkdir(exist_ok=True)
Q_BY_V={10:6.160484653333333,35:14.275194833333334}
PENALTIES=(.05,.25,1.,4.)
VALIDATE_FROM=pd.Timestamp('2024-12-01')

with np.load(WORK.parent/'tj/result/predictions.npz') as old:
    dates=pd.DatetimeIndex(old['origin_time'])
    labels=old['target']
    files=old['source_file']
    stations=old['station']
    voltage=old['voltage_kv']
    pure=old['fredn'].astype('float64').reshape(-1,7,96,40)
    actual=old['actual'].astype('float64').reshape(pure.shape)
    assert pure.shape==(308,7,96,40)

p24,y24,idx24=[],[],[]
for part in ['2024-07-01','2024-10-01']:
    with np.load(WORK/f'oof-{part}.npz') as oof:
        np.testing.assert_array_equal(oof['target'],labels)
        np.testing.assert_array_equal(oof['source_file'],files)
        p24.append(oof['prediction'].reshape(-1,7,96,40))
        y24.append(oof['actual'].reshape(-1,7,96,40))
        idx24.extend(oof['origin'])
p24,y24=np.concatenate(p24),np.concatenate(y24)
idx24=pd.DatetimeIndex(idx24)
target24=(idx24.to_numpy()[:,None]+np.arange(7).astype('timedelta64[D]'))
q=np.array([Q_BY_V[v] for v in voltage])

with np.load(WORK/'ifs.npz') as ifs:
    all_dates=pd.DatetimeIndex(ifs['origin'])
    wx_stations=ifs['stations']
    all_t=ifs['t2m'].reshape(-1,7,24,5).mean(2)
    ids=[list(wx_stations).index(s) for s in stations]
    assert all_dates.is_unique
def match_weather(index):
    matched=all_dates.get_indexer(index)
    assert (matched>=0).all()
    return all_t[matched][:,:,ids]

temp24,temp25=match_weather(idx24),match_weather(dates)
complete24=np.isfinite(temp24).all((1,2))
complete25=np.isfinite(temp25).all((1,2))
train24=(target24[:,-1]<VALIDATE_FROM.to_datetime64()) & complete24
val24=(idx24>=VALIDATE_FROM) & complete24
assert not (train24 & val24).any()
print('Complete weather and overlap:',int(complete24.sum()),int(train24.sum()),int(val24.sum()),int(complete25.sum()),flush=True)
assert train24.sum()>=80 and val24.sum()>=15 and complete25.sum()>=60
def features(index,t,weather):
    td=pd.DatetimeIndex((index.to_numpy()[:,None]+np.arange(7).astype('timedelta64[D]')).ravel())
    phase=2*np.pi*(td.dayofyear.to_numpy()-1)/365.25
    weekday=np.eye(7)[td.dayofweek.to_numpy()][:,1:]
    lead=np.tile(np.eye(7),(len(index),1))[:,1:]
    x=np.column_stack([weekday,lead,np.sin(phase),np.cos(phase)])
    if weather:
        tv=t.reshape(-1)
        x=np.column_stack([x,np.maximum(18-tv,0),np.maximum(tv-22,0)])
    return x,td

def fitpredict(fit_mask,idx_eval,t_eval,penalty,weather):
    fit_idx=idx24[fit_mask]
    res=(y24[fit_mask]-p24[fit_mask]).mean(axis=2).reshape(-1,40).astype('float64')
    if idx_eval.size==0:
        return np.empty((0,7,40))
    correction=np.empty((len(idx_eval)*7,40))
    no_variation=(y24[fit_mask]==0).all(axis=(0,1,2))
    for j in range(40):
        if no_variation[j]:
            correction[:,j]=0
            continue
        x,td=features(fit_idx,temp24[fit_mask,: ,j],weather)
        v,_=features(idx_eval,t_eval[:,:,j],weather)
        _,inv,counts=np.unique(td,return_inverse=True,return_counts=True)
        weights=1/counts[inv]
        center=np.average(x,axis=0,weights=weights)
        scl=np.sqrt(np.average((x-center)**2,axis=0,weights=weights))
        scl=np.where(scl<1e-8,1.,scl)
        x=(x-center)/scl
        v=(v-center)/scl
        y=res[:,j]
        intercept=np.average(y,weights=weights)
        mat=(x*weights[:,None]).T@x
        beta=np.linalg.solve(mat+penalty*weights.sum()*np.eye(mat.shape[0]),(x*weights[:,None]).T@(y-intercept))
        correction[:,j]=intercept+v@beta
    return correction.reshape(len(idx_eval),7,40)

maes={}
for p in PENALTIES:
    shift=fitpredict(train24,idx24[val24],temp24[val24],p,False)
    maes[p]=float(np.abs(p24[val24]+shift[:,:,None,:]-y24[val24]).mean())
p=min(maes,key=maes.get)
print('Calendar-only Dec validation MAE:',maes,'chosen:',p,flush=True)
for turned_on in (False,True):
    shift=fitpredict(train24,idx24[val24],temp24[val24],p,turned_on)
    print('Dec MAE weather='+str(turned_on),np.abs(p24[val24]+shift[:,:,None,:]-y24[val24]).mean())
base=pure[complete25]
truth=actual[complete25]
t=temp25[complete25]
dates25=dates[complete25]
mc=base+fitpredict(complete24,dates25,t,p,False)[:,:,None,:]
mw=base+fitpredict(complete24,dates25,t,p,True)[:,:,None,:]

names=['FreDN','FreDN + calendar','FreDN + calendar + IFS t2m']
errors=np.stack([f-truth for f in [base,mc,mw]],axis=1)
mse=(errors**2).mean(axis=3)
a=100*(1-np.sqrt(mse)/q)
mae=np.abs(errors).mean(axis=3)
stats=np.stack([a,mae,mse],axis=-1) # origin, method, lead day, channel, metric
assert stats.shape==(len(dates25),3,7,40,3)
regimes={'all':np.ones_like(t,dtype=bool),
         'cold_lt18':t<18,'mild_18_to22':(t>=18)&(t<=22),'warm_gt22':t>22}
rows=[]
factors={key:(stations==key) for key in sorted(set(stations))}
factors['all40']=np.ones(len(stations),bool)
factors['10kV']=voltage==10
factors['35kV']=voltage==35
factors['tjz_35kV']=(stations=='tjz')&(voltage==35)
factors['xmjz_35kV']=(stations=='xmjz')&(voltage==35)
for scope,stationmask in factors.items():
    for lead in range(7):
        for regime,temp_mask in regimes.items():
            mask=temp_mask[:,lead,:]&stationmask
            n=int(mask.sum())
            if not n:
                continue
            entry=dict(scope=scope,lead_day=lead+1,regime=regime,
                       origins=int(mask.any(axis=1).sum()),channel_days=n)
            sums=stats[:,:,lead,:,:]*mask[:,None,:,None]
            mm=sums.sum(axis=(0,2))/n
            mm[:,2]=np.sqrt(mm[:,2])
            for j,prefix in enumerate(['base','calendar','calendar_t2m']):
                for k,metric in enumerate(['A','MAE','RMSE']):
                    entry[prefix+'_'+metric]=mm[j,k]
            for k,metric in enumerate(['A','MAE','RMSE']):
                entry['delta_weather_'+metric]=mm[2,k]-mm[1,k]
                entry['delta_final_vs_base_'+metric]=mm[2,k]-mm[0,k]
            rows.append(entry)
table=pd.DataFrame(rows)
table.to_csv(OUT/'IFS预报对照_站点提前日温度分组.csv',index=False)

pos=(dates25-dates25[0]).days.to_numpy()
span=pos[-1]+1
intervals=[]
for block in (14,28):
    rng=np.random.default_rng(2025)
    starts=rng.integers(0,span-block+1,(5000,int(np.ceil(span/block))))
    daily=(starts[:,:,None]+np.arange(block)).reshape(5000,-1)[:,:span]
    counts=np.stack([np.bincount(row,minlength=span)[pos] for row in daily])
    for lead in (0,6):
        for regime,condition in regimes.items():
            mask=condition[:,lead,:]
            den=counts@mask.sum(axis=1)
            valid=den>0
            if mask.any(axis=1).sum()<15 or valid.sum()<4750:
                continue
            pair=stats[:,:,lead,:,:]*mask[:,None,:,None]
            per_origin=pair.sum(2).reshape(len(dates25),-1)
            estimate=(counts[valid]@per_origin).reshape(-1,3,3)/den[valid,None,None]
            estimate[:,:,2]=np.sqrt(estimate[:,:,2])
            for first,second,method in [(2,1,'weather_minus_calendar'),(2,0,'calendar_weather_minus_base'),(1,0,'calendar_minus_base')]:
                ci=np.quantile(estimate[:,first]-estimate[:,second],[.025,.975],axis=0)
                intervals.append([block,lead+1,regime,method,int(valid.sum()),*ci.T.ravel()])
ci=pd.DataFrame(intervals,columns=['block_days','lead_day','regime','comparison','resamples','A_low','A_high','MAE_low','MAE_high','RMSE_low','RMSE_high'])
ci.to_csv(OUT/'IFS配对时间块区间.csv',index=False)
print(table.query("scope=='all40' and lead_day in [1,7]").round(5).to_string(index=False))
print(ci.query("comparison=='weather_minus_calendar' and block_days==14").round(5).to_string(index=False))
cfg=dict(data={'weather_2024_origins':int(complete24.sum()),'oof_folds':{'2024-07-01':86,'2024-10-01':86},
               'weather_2025_origins':int(complete25.sum()),'original_2025_origins':308},
         archive={'model':'ECMWF IFS HRES via Open-Meteo Single Runs','cycle_utc':'00:00','origin_timezone':'Asia/Shanghai',
                  'issue_to_origin_hours':16,'availability':'scheduled availability proxy; no historical subscriber receipt timestamp',
                  'api_url':'https://single-runs-api.open-meteo.com/v1/forecast',
                  'manifest_sha256':sha256((WORK/'ifs-manifest.json').read_bytes()).hexdigest()},
         design={'seed_fredn':42,'OOF_epochs':20,'holdout_start':'2024-12-01','alpha_grid':PENALTIES,'alpha':p,
                 'validation_maes':maes,'residual_target':'observed daily mean minus archived fixed FreDN daily mean',
                 'calendar':'day of week, lead day, annual sin/cos','t2m':'HDD(18) and CDD(22) on forecast daily mean',
                 'sample_weight':'inverse count of repeated valid dates','fit_after_alpha_selection':'all complete OOF dates',
                 'test_forecast_base':'unchanged P7 full-2024 refit archived in FreDN-TJ-P7-Results.zip'},
         uncertainty={'block_days':[14,28],'seed':2025,'resamples':5000,
                      'multiplicity':'pointwise intervals; regime breakdown exploratory'})
(OUT/'IFS实验配置.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
np.savez_compressed(WORK/'daily_corrections.npz',origin=dates25.to_numpy(),stations=stations,
                    target=labels,source_file=files,calendar=(mc-base)[:,:,0,:].astype('float32'),
                    calendar_t2m=(mw-base)[:,:,0,:].astype('float32'))
