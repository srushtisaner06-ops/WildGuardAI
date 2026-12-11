"""Tests for the live pipeline: train/serve parity of the features, and an end-to-end refresh.py run
with the internet replaced by a fake (no real weather or fire data is used).

The parity test is the important one: it proves the features refresh.py builds from a short
100-day window are identical to the ones the notebook builds from the full history.
"""
import json
import re
import zlib

import numpy as np
import pandas as pd
import pytest
import requests

import refresh
import wg_features as wg

NLOC, NCELL = 120, 6


def season(doy):
    return np.exp(-((np.asarray(doy) - 110) / 40.0) ** 2)


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2025-01-01", "2026-03-19")
    nd = len(dates)
    terrain = pd.DataFrame({"latitude": rng.uniform(29.5, 30.2, NLOC), "longitude": rng.uniform(79.0, 79.8, NLOC),
                            "elevation": rng.uniform(300, 3000, NLOC), "slope": rng.uniform(0, 40, NLOC),
                            "aspect": rng.uniform(0, 360, NLOC), "land_cover": rng.choice([10, 20, 30, 40], NLOC).astype(float)})
    s = season(dates.dayofyear.values)[:, None]
    DWF = {"T": pd.DataFrame(15 + 10 * s + rng.normal(0, 2, (nd, NCELL)), index=dates),
           "G": pd.DataFrame(5 + 6 * s + rng.normal(0, 1, (nd, NCELL)), index=dates),
           "R": pd.DataFrame(np.clip(rng.exponential(2, (nd, NCELL)) * (1 - 0.8 * s), 0, None), index=dates),
           "WS": pd.DataFrame(rng.uniform(1, 6, (nd, NCELL)), index=dates)}
    loc_cell = rng.integers(0, NCELL, NLOC)
    F1 = (rng.random((NLOC, nd)) < 0.004 + 0.03 * s.T * (terrain.elevation.values[:, None] < 1800)).astype("int16")
    F5 = np.stack([F1[np.abs(terrain.latitude.values - terrain.latitude[k]) < 0.05].sum(0) for k in range(NLOC)]).astype("int16")
    return dict(dates=dates, terrain=terrain, DWF=DWF, loc_cell=loc_cell, F1=F1, F5=F5)


def test_features_identical_on_full_history_and_short_window(world):
    """Notebook (full history) and refresh.py (last 100 days) must produce the same features for the same day."""
    w = world
    full = wg.FeatureBuilder(w["terrain"], w["loc_cell"], w["DWF"], w["F1"], w["F5"], w["dates"])
    ti = len(w["dates"]) - 1
    a = full.rows(np.array([ti]), labels=False)
    lo = ti - 99
    short = wg.FeatureBuilder(w["terrain"], w["loc_cell"], {k: v.iloc[lo:ti + 1] for k, v in w["DWF"].items()},
                              w["F1"][:, lo:ti + 1], w["F5"][:, lo:ti + 1], w["dates"][lo:ti + 1])
    b = short.rows(np.array([0 + 99]), labels=False)
    cols = [c for c in a.columns if c != "date"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True), check_dtype=False, rtol=1e-5, atol=1e-5)


def test_labels_look_forward_features_look_back(world):
    w = world
    fb = wg.FeatureBuilder(w["terrain"], w["loc_cell"], w["DWF"], w["F1"], w["F5"], w["dates"])
    t = 200
    r = fb.rows(np.array([t]))
    expect7 = (w["F1"][:, t + 1:t + 8].sum(1) > 0).astype(int)
    expect1 = (w["F1"][:, t + 1] > 0).astype(int)
    assert (r.y_7d.values == expect7).all() and (r.y_1d.values == expect1).all()
    assert (r.fire1_7.values == w["F1"][:, t - 6:t + 1].sum(1)).all()          # window ends AT t, never after


def test_adj_undoes_negative_subsampling():
    p = wg.adj(np.array([0.5]), 0.3)[0]
    assert abs(p - 0.3 / 1.3) < 1e-9
    assert wg.adj(np.array([0.2]), 1.0)[0] == pytest.approx(0.2)


# ---------------- end-to-end refresh with a fake internet ----------------
class Resp:
    def __init__(self, code, js=None, text=""):
        self.status_code, self._js, self.text = code, js, text

    def json(self):
        return self._js


@pytest.fixture()
def artifacts(world, tmp_path):
    from xgboost import XGBClassifier
    w = world
    fb = wg.FeatureBuilder(w["terrain"], w["loc_cell"], w["DWF"], w["F1"], w["F5"], w["dates"])
    df = fb.rows(np.arange(89, len(w["dates"]) - 8, 3))
    models = {}
    for h in wg.HORIZONS:
        m = XGBClassifier(n_estimators=30, max_depth=3, tree_method="hist", random_state=0).fit(df[fb.all_features], df["y_" + h])
        models[h] = dict(model=m, features=fb.all_features, neg_keep=1.0, band_cutoffs=[0.1, 0.2, 0.3])
    glat, glon = np.linspace(29.5, 30.2, NCELL), np.linspace(79.0, 79.8, NCELL)
    wg.export_artifacts(tmp_path / "art", models, w["terrain"], w["loc_cell"], glat, glon)
    return tmp_path / "art", glat


def test_refresh_end_to_end(world, artifacts, tmp_path, monkeypatch):
    art, glat = artifacts
    w = world
    today = pd.Timestamp("2026-03-20")
    terrain = w["terrain"]

    def hourly(d0, d1, seed):
        idx = pd.date_range(d0, d1 + pd.Timedelta(hours=23), freq="h")
        r = np.random.default_rng(seed)
        sn = season(idx.dayofyear.values)
        t = 15 + 10 * sn + r.normal(0, 1, len(idx))
        return {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in idx], "temperature_2m": list(t), "dew_point_2m": list(t - 5 - 6 * sn),
                "precipitation": list(np.clip(r.exponential(.1, len(idx)) * (1 - .8 * sn), 0, None)), "wind_speed_10m": list(r.uniform(1, 6, len(idx)))}

    def fake_get(url, params=None, timeout=0):
        if "open-meteo" in url:
            la = [float(x) for x in params["latitude"].split(",")]
            if "past_days" in params:
                d0, d1 = today - pd.Timedelta(days=params["past_days"]), today
            else:
                d0, d1 = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
            out = [{"hourly": hourly(d0, d1, int(x * 1000))} for x in la]
            return Resp(200, out if len(out) > 1 else out[0])
        key, src, bbox, n, d = re.search(r"/csv/([^/]+)/([^/]+)/([^/]+)/(\d+)/(\d{4}-\d\d-\d\d)", url).groups()
        if key != "goodkey":
            return Resp(200, text="Invalid MAP_KEY")
        viirs = "VIIRS" in src
        hdr = ("latitude,longitude,bright_ti4,acq_date,acq_time,confidence,type" if viirs else "latitude,longitude,brightness,acq_date,acq_time,confidence,type")
        lines = [hdr]
        for k in range(int(n)):
            day = pd.Timestamp(d) + pd.Timedelta(days=k)
            r = np.random.default_rng(zlib.crc32(f"{src.split('_NRT')[0].split('_SP')[0]}{day.date()}".encode()))
            for _ in range(r.poisson(3)):
                i = r.integers(NLOC)
                lines.append(f"{terrain.latitude[i]:.5f},{terrain.longitude[i]:.5f},330,{day.date()},1030,{'n' if viirs else '70'},0")
        return Resp(200, text="\n".join(lines) + "\n")

    monkeypatch.setattr(requests, "get", fake_get)
    out = tmp_path / "risk_latest.json"
    payload = refresh.run(art, out, "goodkey", today=today, quiet=True)
    data = json.load(open(out))
    assert data["meta"]["as_of"] == "2026-03-19" and data["meta"]["is_sample"] is False
    assert set(data["horizons"]) == {"1d", "7d"} and len(data["locations"]) == NLOC
    h1, h7 = data["horizons"]["1d"], data["horizons"]["7d"]
    assert (h1["window_start"], h1["window_end"]) == ("2026-03-20", "2026-03-20")          # today
    assert (h7["window_start"], h7["window_end"]) == ("2026-03-20", "2026-03-26")          # next 7 days
    for hz in (h1, h7):
        assert len(hz["scores"]) == NLOC
        assert all(0 <= s["prob"] <= 1 and s["band"] in wg.BANDS and len(s["reasons"]) == 3 for s in hz["scores"])
    assert np.mean([s["prob"] for s in h7["scores"]]) >= np.mean([s["prob"] for s in h1["scores"]])   # a longer window cannot be less likely


def test_refresh_stops_on_bad_key(world, artifacts, tmp_path, monkeypatch):
    art, _ = artifacts
    monkeypatch.setattr(refresh.wg_data, "fetch_weather", lambda *a, **k: {})          # weather is not what is being tested here
    monkeypatch.setattr(requests, "get", lambda url, params=None, timeout=0: Resp(200, text="Invalid MAP_KEY"))
    with pytest.raises(RuntimeError, match="MAP_KEY"):
        refresh.run(art, tmp_path / "x.json", "badkey", today="2026-03-20", quiet=True)
    assert not (tmp_path / "x.json").exists()
