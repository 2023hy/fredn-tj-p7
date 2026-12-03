from pathlib import Path
import os
import numpy as np
import pandas as pd

work=Path(__file__).resolve().parent
with np.load(work/'ifs.npz') as data:
    origin=pd.DatetimeIndex(data['origin'])
    stations=data['stations']
    model=data['t2m'].reshape(-1,7,24,5).mean(axis=2)
grid={'ljz':'G6','qls':'G7','tjz':'G11','xjz':'G6','xmjz':'G11'}
weather=Path(os.environ["TJ_DATA_ROOT"]).expanduser() / "grid_weather-TJ"
target_dates=pd.DatetimeIndex((origin.to_numpy()[:,None]+np.arange(7).astype('timedelta64[D]')).ravel())
eval_idx=origin.year==2025
rows=[]
for i,s in enumerate(stations):
    frame=pd.read_csv(weather/f'{grid[s]}.csv')
    stamps=pd.DatetimeIndex(pd.to_datetime(frame.valid_time,utc=True)).tz_convert('Asia/Shanghai').tz_localize(None)
    refs=pd.Series(frame.t2m.to_numpy()-273.15,index=stamps)
    day_ref=refs.resample('D').mean().reindex(target_dates).to_numpy().reshape(-1,7)
    err=(model[:,:,i]-day_ref)[eval_idx]
    for lead in range(7):
        col=err[:,lead]
        good=np.isfinite(col)
        assert good.any()
        rows.append(dict(station=s,lead_day=lead+1,origins=int(good.sum()),
                         MAE_C=np.abs(col[good]).mean(),bias_C=col[good].mean(),
                         RMSE_C=np.sqrt((col[good]**2).mean())))
df=pd.DataFrame(rows)
df.to_csv(work/'tables/IFS气温误差_对照B1事后天气.csv',index=False)
print(df.groupby('lead_day').MAE_C.mean().round(4).to_string())
