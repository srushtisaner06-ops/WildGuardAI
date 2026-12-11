'''WildGuard AI: shared feature and scoring code.

Used by BOTH the training notebook and refresh.py, so the features the model was
trained on and the features it is scored on can never drift apart.

Definitions
- A row is one location on one date t.
- Features use data up to and including t.
- Label y_1d = any fire detection within 1 km on day t+1.
- Label y_7d = any fire detection within 1 km on days t+1 .. t+7.
'''
import json
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ['Low', 'Moderate', 'High', 'Extreme']
HORIZONS = {'1d': 1, '7d': 7}
HORIZON_LABELS = {'1d': 'Today', '7d': 'Next 7 days'}
LOOKBACK = 90

STATIC_F = ['elevation', 'slope', 'aspect', 'land_cover']
SEASON_F = ['doy_sin', 'doy_cos']
# name -> (which cumulative fire array, first day offset, last day offset) relative to t
FIRE_SPECS = {'fire1_7': ('C1', -6, 0), 'fire1_30': ('C1', -29, 0), 'fire1_90': ('C1', -89, 0),
              'fire5_7': ('C5', -6, 0), 'fire5_30': ('C5', -29, 0)}

LABELS = {'elevation': 'Elevation', 'slope': 'Slope', 'aspect': 'Slope direction', 'land_cover': 'Land cover',
          'doy_sin': 'Time of year', 'doy_cos': 'Time of year',
          'temp_7': 'Air temperature, last 7 days', 'temp_30': 'Air temperature, last 30 days',
          'gap_7': 'Air dryness, last 7 days', 'gap_30': 'Air dryness, last 30 days',
          'rain_7': 'Rain, last 7 days', 'rain_30': 'Rain, last 30 days', 'rain_90': 'Rain, last 90 days',
          'dry_days': 'Days since rain', 'wind_7': 'Wind speed, last 7 days',
          'fire1_7': 'Detections within 1 km, last 7 days', 'fire1_30': 'Detections within 1 km, last 30 days',
          'fire1_90': 'Detections within 1 km, last 90 days', 'fire5_7': 'Detections within 5 km, last 7 days',
          'fire5_30': 'Detections within 5 km, last 30 days'}
LC_NAMES = {10: 'tree cover', 20: 'shrubland', 30: 'grassland', 40: 'cropland', 50: 'built-up', 60: 'bare ground', 80: 'water'}
UNITS = {'temp_7': ' °C', 'temp_30': ' °C', 'gap_7': ' K', 'gap_30': ' K', 'rain_7': ' mm', 'rain_30': ' mm',
         'rain_90': ' mm', 'dry_days': ' days', 'wind_7': ' m/s', 'elevation': ' m', 'slope': '°', 'aspect': '°'}


def days_since(R, thr=1.0, cap=60):
    '''Days since daily rain last reached thr mm, capped. R is a (days x cells) DataFrame.'''
    v = R.values
    out = np.zeros_like(v, dtype='float32')
    c = np.full(v.shape[1], cap, dtype='float32')
    for i in range(len(v)):
        c = np.where(v[i] >= thr, 0, np.minimum(c + 1, cap))
        out[i] = c
    return out


def weather_arrays(DWF):
    '''DWF: dict of (days x cells) DataFrames: T (degC), G (dryness, K), R (rain mm), optional WS (m/s).'''
    roll = lambda df, w, f: getattr(df.rolling(w, min_periods=w), f)().values.astype('float32')
    WF = {'temp_7': roll(DWF['T'], 7, 'mean'), 'temp_30': roll(DWF['T'], 30, 'mean'),
          'gap_7': roll(DWF['G'], 7, 'mean'), 'gap_30': roll(DWF['G'], 30, 'mean'),
          'rain_7': roll(DWF['R'], 7, 'sum'), 'rain_30': roll(DWF['R'], 30, 'sum'), 'rain_90': roll(DWF['R'], 90, 'sum'),
          'dry_days': days_since(DWF['R'])}
    if 'WS' in DWF:
        WF['wind_7'] = roll(DWF['WS'], 7, 'mean')
    return WF


class FeatureBuilder:
    '''terrain: DataFrame (nloc rows) with latitude, longitude and STATIC_F columns.
    loc_cell: weather-cell index of each location. DWF: daily weather. F1, F5: (nloc x days)
    detection counts within 1 km and 5 km. dates: the daily DatetimeIndex shared by all of them.'''

    def __init__(self, terrain, loc_cell, DWF, F1, F5, dates):
        self.terrain, self.loc_cell, self.dates = terrain, np.asarray(loc_cell), pd.DatetimeIndex(dates)
        self.nloc, self.ND = len(terrain), len(self.dates)
        assert all(len(x) == self.ND for x in DWF.values()), 'weather and dates differ in length'
        assert F1.shape == (self.nloc, self.ND) and F5.shape == F1.shape, 'fire arrays do not match locations x dates'
        self.WF = weather_arrays(DWF)
        cum = lambda M: np.concatenate([np.zeros((self.nloc, 1), dtype=np.int32), np.cumsum(M, axis=1, dtype=np.int32)], axis=1)
        self.C = {'C1': cum(F1), 'C5': cum(F5)}
        self.base_features = STATIC_F + SEASON_F + list(self.WF.keys())
        self.all_features = self.base_features + list(FIRE_SPECS.keys())

    def rows(self, ts, labels=True):
        '''Feature rows for every location on each date index in ts (date-major order).'''
        ts = np.asarray(ts)
        nt, nloc, cols = len(ts), self.nloc, {}
        cols['date'] = np.repeat(self.dates.values[ts], nloc)
        cols['id'] = np.tile(np.arange(nloc), nt)
        for c in STATIC_F:
            cols[c] = np.tile(self.terrain[c].values.astype('float32'), nt)
        doy = self.dates.dayofyear.values[ts]
        cols['doy'] = np.repeat(doy, nloc)
        cols['doy_sin'] = np.repeat(np.sin(2 * np.pi * doy / 365.25), nloc).astype('float32')
        cols['doy_cos'] = np.repeat(np.cos(2 * np.pi * doy / 365.25), nloc).astype('float32')
        for k, arr in self.WF.items():
            cols[k] = arr[ts][:, self.loc_cell].ravel()
        for k, (cn, lo, hi) in FIRE_SPECS.items():
            C = self.C[cn]
            cols[k] = (C[:, ts + hi + 1] - C[:, ts + lo]).T.ravel().astype('float32')
        if labels:
            C1 = self.C['C1']
            for h, n in HORIZONS.items():
                cols['y_' + h] = ((C1[:, ts + n + 1] - C1[:, ts + 1]).T.ravel() > 0).astype('int8')
        return pd.DataFrame(cols)


# ---------------- scoring ----------------
def adj(p, neg_keep):
    '''Undo the negative subsampling used in training so scores are real probabilities again.'''
    p = np.clip(np.asarray(p, dtype='float64'), 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * neg_keep
    return odds / (1 + odds)


def fmt_value(f, v, asof):
    if f == 'land_cover':
        return LC_NAMES.get(int(v), str(int(v)))
    if f in ('doy_sin', 'doy_cos'):
        return pd.Timestamp(asof).strftime('%d %b')
    if f in ('temp_7', 'temp_30', 'gap_7', 'gap_30', 'wind_7'):
        return f'{v:.1f}{UNITS[f]}'
    if f.startswith('fire'):
        return f'{v:.0f}'
    return f'{v:.0f}{UNITS.get(f, "")}'


def score_latest(fb, ti, models):
    '''models: {'1d': {'model': fitted XGBClassifier, 'features': [...], 'neg_keep': float, 'band_cutoffs': [3 floats]}, ...}
    Returns {horizon: {'p': array, 'band': array, 'reasons': list of lists}} for date index ti.'''
    import xgboost as xgb
    X = fb.rows(np.array([ti]), labels=False)
    asof = fb.dates[ti]
    out = {}
    for h, cfg in models.items():
        feats = cfg['features']
        missing = [f for f in feats if f not in X.columns]
        assert not missing, f'features missing for {h}: {missing}'
        Xf = X[feats]
        assert not Xf.isna().any().any(), 'NaN in live features (is there at least 90 days of weather?)'
        p = adj(cfg['model'].predict_proba(Xf)[:, 1], cfg['neg_keep'])
        sv = cfg['model'].get_booster().predict(xgb.DMatrix(Xf), pred_contribs=True)[:, :-1]
        q = cfg['band_cutoffs']
        band = np.where(p <= q[0], 'Low', np.where(p <= q[1], 'Moderate', np.where(p <= q[2], 'High', 'Extreme')))
        top3 = np.argsort(-np.abs(sv), axis=1)[:, :3]
        reasons = [[{'feature': feats[j], 'label': LABELS.get(feats[j], feats[j]),
                     'value': fmt_value(feats[j], float(Xf.iloc[i, j]), asof),
                     'effect': 'raises' if sv[i, j] > 0 else 'lowers', 'shap': round(float(sv[i, j]), 3)}
                    for j in top3[i]] for i in range(len(Xf))]
        out[h] = {'p': p, 'band': band, 'reasons': reasons}
    return out


def build_payload(fb, ti, models, weather_through, fires_through, note=None, is_sample=False):
    '''The exact JSON structure the backend serves (risk_latest.json).'''
    sc = score_latest(fb, ti, models)
    asof = fb.dates[ti]
    T = fb.terrain
    horizons = {}
    for h, n in HORIZONS.items():
        if h not in sc:
            continue
        horizons[h] = {
            'label': HORIZON_LABELS[h],
            'window_start': str((asof + pd.Timedelta(days=1)).date()),
            'window_end': str((asof + pd.Timedelta(days=n)).date()),
            'band_cutoffs_prob': [round(float(x), 5) for x in models[h]['band_cutoffs']],
            'scores': [{'id': int(i), 'prob': round(float(sc[h]['p'][i]), 5), 'band': str(sc[h]['band'][i]),
                        'reasons': sc[h]['reasons'][i]} for i in range(fb.nloc)]}
    return {
        'meta': {'as_of': str(asof.date()), 'generated_at': pd.Timestamp.now('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'),
                 'weather_through': str(pd.Timestamp(weather_through).date()), 'fires_through': str(pd.Timestamp(fires_through).date()),
                 'is_sample': bool(is_sample),
                 'note': note or ('Probability of at least one satellite fire detection within 1 km in the window, '
                                  'estimated from data up to the as-of date. Not a forecast of burned area. '
                                  'Reasons are model attributions, not causes.')},
        'locations': [{'id': int(i), 'lat': round(float(T.latitude.iloc[i]), 5), 'lon': round(float(T.longitude.iloc[i]), 5)}
                      for i in range(fb.nloc)],
        'horizons': horizons}


def export_artifacts(art_dir, models, terrain, loc_cell, glat, glon, fetch_days=100):
    '''Write everything refresh.py needs: models, config, locations, weather-cell grid.'''
    art = Path(art_dir)
    art.mkdir(parents=True, exist_ok=True)
    cfg = {'created': pd.Timestamp.now('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'), 'fetch_days': fetch_days,
           'lookback': LOOKBACK, 'horizons': {}}
    for h, m in models.items():
        fn = f'model_{h}.json'
        m['model'].save_model(str(art / fn))
        cfg['horizons'][h] = {'file': fn, 'features': list(m['features']), 'neg_keep': float(m['neg_keep']),
                              'band_cutoffs': [float(x) for x in m['band_cutoffs']]}
    json.dump(cfg, open(art / 'config.json', 'w'), indent=2)
    loc = terrain[['latitude', 'longitude'] + STATIC_F].copy().reset_index(drop=True)
    loc.insert(0, 'id', range(len(loc)))
    loc['cell'] = np.asarray(loc_cell)
    loc.to_csv(art / 'locations.csv', index=False)
    pd.DataFrame({'cell': range(len(glat)), 'latitude': np.asarray(glat), 'longitude': np.asarray(glon)}).to_csv(art / 'cells.csv', index=False)
    return cfg
