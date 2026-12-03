from pathlib import Path
import numpy as np
import pandas as pd

WORK=Path(__file__).resolve().parent
OUT=WORK/'tables'
OUT.mkdir(exist_ok=True)
source=WORK.parent/'tj/result/predictions.npz'
with np.load(source) as data:
    actual=data['actual'].astype('float64')
    pred=data['fredn'].astype('float64')
    week=data['weekly_repeat'].astype('float64')
    origin=data['origin_time']
    voltage=data['voltage_kv']
    stations=data['station']
    series=data['target']
    files=data['source_file']
q=np.where(voltage==10,6.160484653333333,14.275194833333334)
diff=(pred-actual).reshape(-1,7,96,40)
weekdiff=(week-actual).reshape(diff.shape)
mse=(diff**2).mean(axis=2)
a=100*(1-np.sqrt(mse)/q)
a_week=100*(1-np.sqrt((weekdiff**2).mean(axis=2))/q)
rows=[]
for station in sorted(set(stations)):
    for level in ['all',10,35]:
        mask=(stations==station)
        if level!='all':
            mask &= voltage==level
        for index in range(7):
            dev=diff[:,index,:,mask]
            subset_mse=mse[:,index,mask]
            rows.append(dict(station=station,voltage_group=level,lead_day=index+1,
                             origins=len(origin),channels=int(mask.sum()),A=a[:,index,mask].mean(),
                             delta_A_vs_week=(a-a_week)[:,index,mask].mean(),
                             MAE=np.abs(dev).mean(),bias=dev.mean(),
                             pooled_RMSE=np.sqrt(subset_mse.mean()),
                             share_total_squared_error_pct=100*subset_mse.sum()/mse[:,index].sum(),
                             P90_channel_day_RMSE=np.quantile(np.sqrt(subset_mse),.9)))
table=pd.DataFrame(rows)
assert len(table)==105
for day in range(1,8):
    assert np.isclose(table[(table.voltage_group=='all')&(table.lead_day==day)].share_total_squared_error_pct.sum(),100)
table.to_csv(OUT/'FreDN站点_电压_提前日.csv',index=False)
counts=[]
for j,station in enumerate(stations):
    d1=mse[:,0,j].sum()
    d7=mse[:,6,j].sum()
    counts.append(dict(station=station,target=series[j],source_file=files[j],voltage_kv=voltage[j],
                       D1_A=a[:,0,j].mean(),D7_A=a[:,6,j].mean(),
                       D7_MAE=np.abs(diff[:,6,:,j]).mean(),D7_bias=diff[:,6,:,j].mean(),
                       D7_RMSE=np.sqrt(mse[:,6,j].mean()),
                       D7_SSE_share_pct=100*d7/mse[:,6].sum(),
                       share_of_D7_minus_D1_SSE_pct=100*(d7-d1)/(mse[:,6].sum()-mse[:,0].sum())))
rank=pd.DataFrame(counts).sort_values('D7_SSE_share_pct',ascending=False)
rank.to_csv(OUT/'FreDN通道远期误差分解.csv',index=False)
print(table[(table.voltage_group=='all')&table.lead_day.isin([1,7])].round(4).to_string(index=False))
print(table[(table.voltage_group==35)&(table.lead_day==7)].round(4).to_string(index=False))
print(rank.head(8).round(4).to_string(index=False))
