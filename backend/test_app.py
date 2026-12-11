"""API tests. They run against whatever risk_latest.json / evaluation_recent.json sit in this folder
(the sample files by default), and expected values are read from the files, not typed here."""
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)
L = app_module.data()
N = len(L.ds.locations)
RAW = json.load(open(app_module.RISK_PATH, encoding="utf-8"))


def test_health():
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["points"] == N and h["risk_loaded"] is True
    assert set(h["horizons"]) == set(RAW["horizons"]) and h["as_of"] == RAW["meta"]["as_of"]


def test_forecast_info_windows():
    r = client.get("/forecast-info").json()
    assert r["as_of"] == RAW["meta"]["as_of"] and "age_days" in r and "stale" in r
    for h, hz in RAW["horizons"].items():
        assert r["horizons"][h]["window_start"] == hz["window_start"] and r["horizons"][h]["window_end"] == hz["window_end"]


@pytest.mark.parametrize("h", ["1d", "7d"])
def test_risk_map_all_and_filtered(h):
    r = client.get("/risk-map", params={"horizon": h}).json()
    assert r["count"] == N and set(r["points"][0]) == {"id", "lat", "lon", "prob", "band"}
    top = client.get("/risk-map", params={"horizon": h, "band": "Extreme"}).json()
    assert all(p["band"] == "Extreme" for p in top["points"])
    assert all(p["prob"] >= 0.5 for p in client.get("/risk-map", params={"horizon": h, "min_prob": 0.5}).json()["points"])


def test_risk_map_bad_params():
    assert client.get("/risk-map", params={"band": "Huge"}).status_code == 422
    assert client.get("/risk-map", params={"horizon": "30d"}).status_code == 422


def test_risk_detail_has_both_horizons_with_reasons_and_action():
    pid = L.ds.locations[0].id
    r = client.get(f"/risk/{pid}").json()
    assert r["id"] == pid and set(r["horizons"]) == set(RAW["horizons"])
    for hz in r["horizons"].values():
        assert len(hz["reasons"]) == 3 and hz["action"] and 0 <= hz["prob"] <= 1


def test_risk_unknown_id_404():
    assert client.get("/risk/99999999").status_code == 404


@pytest.mark.parametrize("h", ["1d", "7d"])
def test_alerts_only_high_extreme_sorted(h):
    r = client.get("/alerts", params={"horizon": h, "limit": 20}).json()
    assert r["returned"] == len(r["alerts"]) <= 20
    assert all(a["band"] in ("High", "Extreme") for a in r["alerts"])
    probs = [a["prob"] for a in r["alerts"]]
    assert probs == sorted(probs, reverse=True)


@pytest.mark.parametrize("h", ["1d", "7d"])
def test_summary_counts_add_up(h):
    s = client.get("/summary", params={"horizon": h}).json()
    assert sum(s["band_counts"].values()) == s["total_points"] == N and len(s["band_cutoffs_prob"]) == 3
    assert s["window_start"] == RAW["horizons"][h]["window_start"]


@pytest.mark.parametrize("h", ["1d", "7d"])
def test_bands_consistent_with_probability(h):
    by = {b: [s.prob for s in L.ds.horizons[h].scores if s.band == b] for b in app_module.BANDS}
    for lo, hi in zip(app_module.BANDS, app_module.BANDS[1:]):
        if by[lo] and by[hi]:
            assert min(by[hi]) >= max(by[lo]) - 1e-9, f"{h}: {lo}/{hi} overlap"


def test_evaluation_and_shap():
    ev = client.get("/evaluation").json()
    assert set(ev["horizons"]) == {"1d", "7d"} and "limitations" in ev
    s = client.get("/shap-global", params={"horizon": "7d"}).json()
    vals = [f["mean_abs_shap"] for f in s["features"]]
    assert vals == sorted(vals, reverse=True) and abs(sum(f["share_of_total"] for f in s["features"]) - 1) < 0.01


def test_stale_flag(monkeypatch):
    monkeypatch.setenv("WG_TODAY", "2099-01-01")
    assert client.get("/forecast-info").json()["stale"] is True
    monkeypatch.setenv("WG_TODAY", RAW["meta"]["as_of"])
    assert client.get("/forecast-info").json()["stale"] is False


def _write(path, obj):
    path.write_text(json.dumps(obj))


def test_bad_file_rejected_by_validator(tmp_path):
    bad = json.loads(json.dumps(RAW))
    bad["horizons"]["7d"]["scores"][0]["band"] = "Nope"
    _write(tmp_path / "bad.json", bad)
    with pytest.raises(Exception):
        app_module.load_dataset(tmp_path / "bad.json")
    short = json.loads(json.dumps(RAW))
    short["horizons"]["7d"]["scores"].pop()
    _write(tmp_path / "short.json", short)
    with pytest.raises(ValueError):
        app_module.load_dataset(tmp_path / "short.json")


def test_hot_reload_and_bad_file_keeps_last_good(tmp_path, monkeypatch):
    """A new risk_latest.json is picked up without restart; a broken one is ignored."""
    p = tmp_path / "risk.json"
    _write(p, RAW)
    store = app_module.FileStore(p, app_module.load_dataset, "risk")
    assert store.get().ds.meta.as_of == RAW["meta"]["as_of"]
    newer = json.loads(json.dumps(RAW))
    newer["meta"]["as_of"] = "2030-01-02"
    time.sleep(0.02)
    _write(p, newer)
    os.utime(p, (time.time() + 5, time.time() + 5))
    assert store.get().ds.meta.as_of == "2030-01-02"
    p.write_text("{ not json")
    os.utime(p, (time.time() + 10, time.time() + 10))
    assert store.get().ds.meta.as_of == "2030-01-02" and store.error                  # last good kept, error recorded


def test_missing_file_is_503_not_crash(tmp_path):
    store = app_module.FileStore(tmp_path / "nope.json", app_module.load_dataset, "risk")
    with pytest.raises(app_module.HTTPException) as e:
        store.get()
    assert e.value.status_code == 503
