"""Read original forecasts, align load histories, and verify every hourly IFS input."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent
WORK = Path(os.environ.get('TJ_EXPERIMENT_WORK', PROJECT.parents[1]/'work'))
DATA = Path(os.environ["TJ_DATA_ROOT"]).expanduser()
META_KEYS = ('station', 'source_file', 'target', 'voltage_kv')


@dataclass
class Windows:
    dates: pd.DatetimeIndex
    base: np.ndarray       # N, 7 days, 96 quarters, 40 channels
    actual: np.ndarray
    history: np.ndarray    # same axes, starting at midnight 7 days before origin
    weather: np.ndarray    # N, 7 days, 24 hours, 5 stations


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_load_history(meta, dates, actual, expected_hashes):
    q15 = pd.Timedelta(minutes=15)
    slots = np.arange(672)
    history = np.empty((len(dates),672,len(meta)), dtype=np.float32)
    for file, group in meta.groupby('source_file', sort=False):
        path = DATA/'load-TJ'/file
        assert digest(path) == expected_hashes['load-TJ/'+file], f'Changed load file: {file}'
        table = pd.read_csv(path, usecols=['timestamp', *group.target])
        ix = pd.DatetimeIndex(pd.to_datetime(table['timestamp']))
        assert ix.is_unique and ix.equals(pd.date_range(ix[0], periods=len(ix), freq=q15))
        origin_pos = ix.get_indexer(dates)
        assert (origin_pos >= 672).all() and (origin_pos + 671 < len(ix)).all()
        hist_pos = origin_pos[:,None] - 672 + slots
        np.testing.assert_array_equal(ix[hist_pos[:,-1]], dates-q15)
        values = table[group.target.tolist()].to_numpy(dtype=np.float32)
        history[:,:,group.index] = values[hist_pos]
        # Verify both the target time axis and the channel order; targets never enter features.
        np.testing.assert_array_equal(values[origin_pos[:,None] + slots], actual[:,:,group.index])
    assert np.isfinite(history).all()
    return history.reshape(len(dates),7,96,len(meta))


def read_weather(opt, dates):
    manifest_path = opt/'ifs-manifest.json'
    prior_cfg = json.loads((opt/'tables/IFS实验配置.json').read_text())['archive']
    assert digest(manifest_path) == prior_cfg['manifest_sha256']
    manifest = {pd.Timestamp(row['origin']): row for row in json.loads(manifest_path.read_text())}
    with np.load(opt/'ifs.npz') as wx:
        wx_dates = pd.DatetimeIndex(wx['origin'])
        station_names = wx['stations']
        assert wx_dates.is_unique and len(manifest) == len(wx_dates) == len(dates)
        pos = wx_dates.get_indexer(dates)
        assert min(pos) >= 0
        temperature = wx['t2m'][pos]
    assert temperature.shape == (len(dates),168,5) and np.isfinite(temperature).all()
    np.testing.assert_array_equal(station_names, ['ljz','qls','tjz','xjz','xmjz'])
    audit = []
    for i,date in enumerate(dates):
        origin_utc = date.tz_localize('Asia/Shanghai').tz_convert('UTC').tz_localize(None)
        issue_utc = pd.Timestamp(manifest[date]['run_utc'])
        assert origin_utc - issue_utc == pd.Timedelta(hours=16)
        assert issue_utc.hour == 0
        raw = (opt/'ifs-cache'/f'{date:%Y-%m-%d}.json').read_bytes()
        assert sha256(raw).hexdigest() == manifest[date]['sha256']
        target_hours = pd.date_range(origin_utc, periods=168, freq='h').strftime('%Y-%m-%dT%H:%M').tolist()
        sites = json.loads(raw)
        assert len(sites) == len(station_names)
        for k,site in enumerate(sites):
            assert site['utc_offset_seconds'] == 0 and site['hourly_units']['temperature_2m'] == '°C'
            hourly = site['hourly']
            assert hourly['time'][0] == issue_utc.strftime('%Y-%m-%dT%H:%M')
            assert hourly['time'][16:184] == target_hours
            np.testing.assert_array_equal(hourly['temperature_2m'][16:184], temperature[i,:,k])
        audit.append({'origin_beijing': date, 'issue_utc': issue_utc, 'first_valid_utc': origin_utc,
                      'last_valid_utc': target_hours[-1], 'hours_per_station':168,
                      'raw_sha256':manifest[date]['sha256']})
    return temperature.reshape(len(dates),7,24,-1), station_names, pd.DataFrame(audit)


def read_data():
    base_dir = WORK/'tj/result'
    opt = WORK/'tj-opt'
    cfg = json.loads((base_dir/'run_config.json').read_text())
    with np.load(base_dir/'predictions.npz') as old:
        meta = pd.DataFrame({k:old[k] for k in META_KEYS})
        test_dates = pd.DatetimeIndex(old['origin_time'])
        base25, y25 = old['fredn'], old['actual']
        archived_week = old['weekly_repeat']
        np.testing.assert_array_equal(old['lead_step'], np.arange(1,673))
    assert len(meta) == 40 and not meta.duplicated(['source_file','target']).any()
    base24, y24, origin24 = [], [], []
    for start in ['2024-07-01','2024-10-01']:
        with np.load(opt/f'oof-{start}.npz') as part:
            for key in META_KEYS:
                np.testing.assert_array_equal(part[key], meta[key])
            origin24.extend(part['origin'])
            base24.append(part['prediction'])
            y24.append(part['actual'])
    idx24 = pd.DatetimeIndex(origin24)
    assert len(idx24) == 172 and len(test_dates) == 308
    assert max(idx24 + pd.Timedelta(days=6)) < min(test_dates)
    dates = idx24.append(test_dates)
    assert dates.is_unique and dates.is_monotonic_increasing and dates.equals(dates.normalize())
    base = np.concatenate([*base24, base25])
    actual = np.concatenate([*y24, y25])
    assert np.isfinite(base).all() and np.isfinite(actual).all()
    history = read_load_history(meta, dates, actual, cfg['input_hashes'])
    np.testing.assert_array_equal(history[len(idx24):].reshape(archived_week.shape), archived_week)
    weather, weather_stations, audit = read_weather(opt, dates)
    station_map = pd.Index(weather_stations).get_indexer(meta.station)
    assert min(station_map) >= 0
    q = meta.voltage_kv.astype(str).map(cfg['Q']).to_numpy()
    excluded = {(file,target) for file,target,*_ in cfg['split']['excluded_optimization_channel']}
    active = np.array([(f,t) not in excluded for f,t in zip(meta.source_file,meta.target)])
    assert active.sum() == 39 and np.isfinite(q).all()
    def windows(index, sl):
        shp = (len(index),7,96,len(meta))
        return Windows(index,base[sl].reshape(shp),actual[sl].reshape(shp),history[sl],weather[sl])
    cal = windows(idx24, slice(0,len(idx24)))
    test = windows(test_dates, slice(len(idx24),None))
    return cal, test, meta, q, active, station_map, weather_stations, audit
