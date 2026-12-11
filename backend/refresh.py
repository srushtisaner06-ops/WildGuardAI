'''WildGuard AI daily refresh: pull the latest weather and fire detections, score every
location for TODAY and the NEXT 7 DAYS, and write risk_latest.json for the backend.

    set FIRMS_MAP_KEY=your_key        (Windows)      export FIRMS_MAP_KEY=your_key   (Mac/Linux)
    python refresh.py

Needs the files the training notebook exports into ./artifacts (see README).
The backend notices the new file by itself; no restart needed.
Schedule it once a day (cron or Windows Task Scheduler). It takes a few minutes.
'''
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import wg_data
import wg_features as wg


def load_artifacts(art):
    from sklearn.neighbors import BallTree
    from xgboost import XGBClassifier
    cfg = json.load(open(art / 'config.json'))
    loc = pd.read_csv(art / 'locations.csv')
    cells = pd.read_csv(art / 'cells.csv')
    models = {}
    for h, c in cfg['horizons'].items():
        m = XGBClassifier()
        m.load_model(str(art / c['file']))
        models[h] = {'model': m, 'features': c['features'], 'neg_keep': c['neg_keep'], 'band_cutoffs': c['band_cutoffs']}
    tree = BallTree(np.radians(loc[['latitude', 'longitude']].values), metric='haversine')
    return cfg, loc, cells, models, tree


def run(art, out, key, today=None, quiet=False):
    log = (lambda *a: None) if quiet else print
    cfg, loc, cells, models, tree = load_artifacts(Path(art))
    today = pd.Timestamp(today or pd.Timestamp.now('UTC').tz_localize(None)).normalize()
    asof = today - pd.Timedelta(days=1)                       # last COMPLETE day; windows start today
    start = asof - pd.Timedelta(days=cfg.get('fetch_days', 100) - 1)
    nloc = len(loc)

    log(f'as of {asof.date()} | scoring windows start {today.date()} | fetching {start.date()} -> {today.date()}')
    W = wg_data.fetch_weather(cells.latitude.values, cells.longitude.values, start, today)
    bbox = f'{loc.longitude.min() - 0.1:.3f},{loc.latitude.min() - 0.1:.3f},{loc.longitude.max() + 0.1:.3f},{loc.latitude.max() + 0.1:.3f}'
    fires, info = wg_data.fetch_fires(bbox, start, today, key)
    log(f'fire detections fetched: {len(fires)} (calls {info["calls"]}, failed chunks {info["failed_chunks"]})')

    dates = pd.date_range(start, asof)                        # drop today's partial day
    W = {k: v.loc[dates] for k, v in W.items()}
    fires = fires[fires.date <= asof]
    F1 = wg_data.daily_counts(tree, fires, start, len(dates), nloc, 1)
    F5 = wg_data.daily_counts(tree, fires, start, len(dates), nloc, 5)

    fires_through = fires.date.max() if len(fires) else None
    if fires_through is None or fires_through < asof - pd.Timedelta(days=3):
        sys.exit(f'STOP: newest fire detection is {fires_through}. Fire data is lagging, so recent weeks would look falsely quiet. '
                 'Nothing was written. Try again later.')
    if W['T'].isna().any().any() or W['R'].isna().any().any():
        sys.exit('STOP: weather has gaps. Nothing was written.')

    fb = wg.FeatureBuilder(loc, loc.cell.values, W, F1, F5, dates)
    payload = wg.build_payload(fb, len(dates) - 1, models, weather_through=asof, fires_through=fires_through)
    out = Path(out)
    tmp = out.with_suffix('.tmp')
    json.dump(payload, open(tmp, 'w'))
    os.replace(tmp, out)                                      # atomic: the backend never reads a half-written file
    for h, hz in payload['horizons'].items():
        counts = pd.Series([s['band'] for s in hz['scores']]).value_counts().reindex(wg.BANDS).fillna(0).astype(int)
        log(f'{hz["label"]:12s} {hz["window_start"]} -> {hz["window_end"]}: {counts.to_dict()}')
    log('wrote', out)
    return payload


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--artifacts', default=str(HERE / 'artifacts'))
    ap.add_argument('--out', default=str(HERE / 'risk_latest.json'))
    ap.add_argument('--today', default=None, help='override today (YYYY-MM-DD), for testing')
    a = ap.parse_args()
    key = os.environ.get('FIRMS_MAP_KEY', '').strip()
    if not key:
        sys.exit('Set FIRMS_MAP_KEY first (free key: firms.modaps.eosdis.nasa.gov/api/map_key).')
    run(a.artifacts, a.out, key, a.today)
