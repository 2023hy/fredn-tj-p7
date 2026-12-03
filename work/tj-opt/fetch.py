from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError
from hashlib import sha256
import json
import os
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'ifs-cache'
CACHE.mkdir(exist_ok=True)
with np.load(ROOT.parent/'tj/result/predictions.npz') as archive:
    test=pd.DatetimeIndex(archive['origin_time'])
cal=pd.date_range('2024-07-01','2024-09-24').append(pd.date_range('2024-10-01','2024-12-25'))
lat = os.environ["TJ_IFS_LATITUDES"]
lon = os.environ["TJ_IFS_LONGITUDES"]
stations=['ljz','qls','tjz','xjz','xmjz']

def fetch(origin):
    path=CACHE/(origin.strftime('%Y-%m-%d')+'.json')
    # Beijing midnight is 16:00 UTC on the previous calendar date.
    # Use that UTC day's 00 cycle, with a 16-hour initialization-to-origin gap.
    issue=origin-pd.Timedelta(days=1)
    params=dict(latitude=lat,longitude=lon,models='ecmwf_ifs',run=issue.strftime('%Y-%m-%dT00:00'),
                hourly='temperature_2m',forecast_days=8,timezone='GMT')
    url='https://single-runs-api.open-meteo.com/v1/forecast?'+urlencode(params)
    if path.exists():
        raw=path.read_bytes()
    else:
        for attempt in range(4):
            try:
                with urlopen(url,timeout=25) as response:
                    raw=response.read()
                break
            except (OSError, HTTPError) as exc:
                if attempt==3:
                    raise
                time.sleep((3,7,15)[attempt])
    values=json.loads(raw)
    if not isinstance(values,list) or len(values)!=5:
        raise ValueError(f'Unexpected station response {origin}: {str(values)[:300]}')
    origin_utc=origin-pd.Timedelta(hours=8)
    targets=pd.date_range(origin_utc,periods=168,freq='h')
    outputs=[]
    for station,row in zip(stations,values):
        hours=row['hourly']
        dates=pd.DatetimeIndex(pd.to_datetime(hours['time']))
        if dates[0] != issue or not dates.is_unique:
            raise ValueError(f'Run date mismatch for {origin} {station}')
        if row['hourly_units']['temperature_2m']!='°C':
            raise ValueError(f'Unit mismatch: {origin} {station}')
        x=pd.Series(hours['temperature_2m'],index=dates,dtype=float).reindex(targets).to_numpy()
        if not np.isfinite(x).all():
            raise ValueError(f'Missing IFS hours: {origin} {station}, {np.isfinite(x).sum()}/168')
        outputs.append(x)
    if not path.exists():
        path.write_bytes(raw)
    return np.stack(outputs,axis=-1),sha256(raw).hexdigest()

def get(origin):
    try:
        return fetch(origin)
    except Exception as exc:
        return exc

if __name__=='__main__':
    all_dates=cal.append(test)
    assert len(all_dates)==480
    wanted=[]
    manifest=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,(origin,item) in enumerate(zip(all_dates,pool.map(get,all_dates)),1):
            if isinstance(item,Exception):
                print(f'{origin.date()} unavailable: {item}',flush=True)
                wanted.append(np.full((168,5),np.nan))
                manifest.append(dict(origin=origin.isoformat(),status=str(item)))
            else:
                x,digest=item
                wanted.append(x)
                manifest.append(dict(origin=origin.isoformat(),run_utc=(origin-pd.Timedelta(days=1)).isoformat(),sha256=digest))
            if i%30==0 or i==len(all_dates):
                print(f'Validated {i}/{len(all_dates)} origin responses; {sum("sha256" in x for x in manifest)} complete',flush=True)
    np.savez_compressed(ROOT/'ifs.npz',origin=all_dates.to_numpy(dtype='datetime64[ns]'),
                        t2m=np.stack(wanted),stations=stations)
    (ROOT/'ifs-manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
