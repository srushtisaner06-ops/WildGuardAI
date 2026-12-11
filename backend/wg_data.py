'''Live data fetchers for WildGuard AI.

Weather: Open-Meteo (no key). ERA5 archive for older days, the recent-weather feed for the last few days
the archive does not have yet. Open-Meteo's free tier is for non-commercial use.
Fires: NASA FIRMS area API (free MAP_KEY). Standard-processing (SP) plus near-real-time (NRT) files,
de-duplicated, with the same cleaning rules the model was trained on.
'''
import io
import time

import numpy as np
import pandas as pd
import requests

ARCH_URL = 'https://archive-api.open-meteo.com/v1/archive'
FC_URL = 'https://api.open-meteo.com/v1/forecast'
HOURLY = 'temperature_2m,dew_point_2m,precipitation,wind_speed_10m'
FIRMS_FAMILIES = ['MODIS', 'VIIRS_SNPP', 'VIIRS_NOAA20']      # same three products used for training


def _om_get(url, params, tries=6):
    for i in range(tries):
        r = requests.get(url, params=params, timeout=180)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(20 * (i + 1))
            continue
        if r.status_code == 400 and 'models' in params:
            params = {k: v for k, v in params.items() if k != 'models'}
            continue
        raise RuntimeError(f'Open-Meteo {r.status_code}: {r.text[:300]}')
    raise RuntimeError('Open-Meteo rate limit: wait a few minutes and run again')


def _om_daily(glat, glon, url, extra):
    '''Daily T, D (dewpoint), R (rain mm), WS (m/s) per weather cell, long format, UTC dates.'''
    frames = []
    for c0 in range(0, len(glat), 13):
        la, lo = glat[c0:c0 + 13], glon[c0:c0 + 13]
        js = _om_get(url, dict(latitude=','.join(f'{x:.4f}' for x in la), longitude=','.join(f'{x:.4f}' for x in lo),
                               hourly=HOURLY, wind_speed_unit='ms', timezone='UTC', **extra))
        js = js if isinstance(js, list) else [js]
        for k, j in enumerate(js):
            h = pd.DataFrame(j['hourly'])
            h['time'] = pd.to_datetime(h['time'])
            h = h.set_index('time')
            d = pd.DataFrame({'T': h.temperature_2m.resample('1D').mean(), 'D': h.dew_point_2m.resample('1D').mean(),
                              'R': h.precipitation.resample('1D').sum(min_count=1), 'WS': h.wind_speed_10m.resample('1D').mean()})
            d['cell'] = c0 + k
            frames.append(d)
        time.sleep(0.4)
    out = pd.concat(frames)
    out.index.name = 'time'
    return out


def fetch_weather(glat, glon, start, today):
    '''Daily weather for start..today as {'T','G','R','WS'}: DataFrames (days x cells) in the units the model uses.'''
    start, today = pd.Timestamp(start).normalize(), pd.Timestamp(today).normalize()
    ncell = len(glat)
    arch_end = today - pd.Timedelta(days=6)                     # ERA5 archive lags about 5 days
    parts = []
    a = start
    while a <= arch_end:
        b = min(a + pd.Timedelta(days=89), arch_end)
        parts.append(_om_daily(glat, glon, ARCH_URL, dict(start_date=a.date().isoformat(), end_date=b.date().isoformat(), models='era5')))
        a = b + pd.Timedelta(days=1)
    fc = _om_daily(glat, glon, FC_URL, dict(past_days=8, forecast_days=1))
    parts.append(fc[fc.index > max(arch_end, start - pd.Timedelta(days=1))])
    long = pd.concat(parts).reset_index().drop_duplicates(['time', 'cell']).set_index('time')
    idx = pd.date_range(start, today)
    W = {v: long.reset_index().pivot(index='time', columns='cell', values=v).reindex(index=idx, columns=range(ncell))
         for v in ['T', 'D', 'R', 'WS']}
    for v in W:
        x = W[v].ffill(limit=3).bfill(limit=3)
        W[v] = x.fillna(x.mean())
    return {'T': W['T'], 'G': W['T'] - W['D'], 'R': W['R'], 'WS': W['WS']}


def _clean(df, fam):
    '''Same rules as training: vegetation-fire type only (when the column exists), MODIS confidence >= 30, VIIRS not low.'''
    if len(df) == 0:
        return pd.DataFrame(columns=['latitude', 'longitude', 'date', 'fam'])
    if 'type' in df.columns:
        df = df[df['type'] == 0]
    if 'bright_ti4' in df.columns:
        df = df[df['confidence'].astype(str).str.lower() != 'l']
    else:
        df = df[pd.to_numeric(df['confidence'], errors='coerce') >= 30]
    df = df.copy()
    df['date'] = pd.to_datetime(df['acq_date'])
    df['fam'] = fam
    return df[['latitude', 'longitude', 'date', 'fam']]


def fetch_fires(bbox, start, today, key):
    '''FIRMS detections for start..today inside bbox "west,south,east,north". Returns latitude, longitude, date.'''
    start, today = pd.Timestamp(start).normalize(), pd.Timestamp(today).normalize()
    pulls, errors, calls = [], [], 0
    nrt_from = max(start, today - pd.Timedelta(days=150))
    for fam in FIRMS_FAMILIES:
        for suffix, d0 in [('SP', start), ('NRT', nrt_from)]:
            d = d0
            while d <= today:
                n = int(min(5, (today - d).days + 1))
                calls += 1
                r = requests.get(f'https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{fam}_{suffix}/{bbox}/{n}/{d.date()}', timeout=120)
                if r.status_code == 200 and r.text.startswith('latitude'):
                    pulls.append(_clean(pd.read_csv(io.StringIO(r.text)), fam))
                else:
                    errors.append((f'{fam}_{suffix}', str(d.date()), r.status_code, r.text[:100]))
                d += pd.Timedelta(days=5)
                time.sleep(0.15)
    if not pulls:
        raise RuntimeError(f'FIRMS returned nothing. Check FIRMS_MAP_KEY. First error: {errors[:1]}')
    if any('invalid' in e[3].lower() for e in errors):
        raise RuntimeError(f'FIRMS rejected the MAP_KEY: {errors[0]}')
    f = pd.concat(pulls, ignore_index=True)
    f['date'] = pd.to_datetime(f['date'])
    f[['latitude', 'longitude']] = f[['latitude', 'longitude']].astype(float)
    f = f.drop_duplicates(['latitude', 'longitude', 'date', 'fam'])
    return f[['latitude', 'longitude', 'date']], {'calls': calls, 'failed_chunks': len(errors)}


def daily_counts(tree, fires, window_start, nd, nloc, radius_km):
    '''(nloc x nd) int16 detections within radius_km of each location per day. tree: BallTree (haversine) on locations.'''
    M = np.zeros((nloc, nd), dtype=np.int16)
    if len(fires) == 0:
        return M
    day = (fires.date - pd.Timestamp(window_start)).dt.days.values
    keep = (day >= 0) & (day < nd)
    xy = np.radians(fires.loc[keep, ['latitude', 'longitude']].values)
    for li, d in zip(tree.query_radius(xy, r=radius_km / 6371), day[keep]):
        if len(li):
            M[li, d] += 1
    return M
