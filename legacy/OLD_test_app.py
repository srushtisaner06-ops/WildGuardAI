import json
import pytest
from fastapi.testclient import TestClient
import app as app_module

client = TestClient(app_module.app)
N = len(app_module.DS.points)


def test_health():
    r = client.get("/health"); assert r.status_code == 200 and r.json()["points"] == N


def test_risk_map_all_and_filtered():
    r = client.get("/risk-map").json()
    assert r["count"] == N and set(r["points"][0]) == {"id", "lat", "lon", "prob", "band"}
    hi = client.get("/risk-map", params={"band": "Extreme"}).json()
    assert hi["count"] > 0 and all(p["band"] == "Extreme" for p in hi["points"])


def test_risk_map_bad_band():
    assert client.get("/risk-map", params={"band": "Huge"}).status_code == 422


def test_risk_detail_has_reasons_and_action():
    pid = app_module.DS.points[0].id
    r = client.get(f"/risk/{pid}").json()
    assert r["id"] == pid and len(r["reasons"]) == 3 and r["action"]


def test_risk_unknown_id_404():
    assert client.get("/risk/99999999").status_code == 404


def test_alerts_only_high_extreme_sorted():
    r = client.get("/alerts", params={"limit": 20}).json()
    assert r["returned"] == len(r["alerts"]) <= 20
    assert all(a["band"] in ("High", "Extreme") for a in r["alerts"])
    probs = [a["prob"] for a in r["alerts"]]
    assert probs == sorted(probs, reverse=True)


def test_summary_counts_add_up():
    s = client.get("/summary").json()
    assert sum(s["band_counts"].values()) == s["total_points"] == N
    assert len(s["band_cutoffs_prob"]) == 3


def test_bands_consistent_with_probability():
    """Higher band never has a lower probability than a lower band's max."""
    by = {b: [p.prob for p in app_module.DS.points if p.band == b] for b in app_module.BANDS}
    for lo, hi in zip(app_module.BANDS, app_module.BANDS[1:]):
        assert min(by[hi]) >= max(by[lo]) - 1e-9, f"{lo}/{hi} overlap"


def test_bad_json_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"meta": {"band_cutoffs_prob": [], "note": ""},
                               "points": [{"id": 1, "lat": 1, "lon": 1, "prob": .5,
                                           "band": "Nope", "reasons": []}]}))
    with pytest.raises(Exception):
        app_module.load_dataset(bad)
