"""Tests for /metrics, /validation, /shap-global.

Expected values are read independently from evaluation_results.json, so no
metric is typed into this file. test_app.py is untouched.
"""
import json
import pytest
from fastapi.testclient import TestClient
import app as app_module

client = TestClient(app_module.app)
RAW = json.load(open(app_module.EVAL_PATH, encoding="utf-8"))
HAS_VALIDATION = "validation" in RAW and "interpretation" in RAW
needs_validation = pytest.mark.skipif(
    not HAS_VALIDATION, reason="evaluation_results.json has no validation section yet (run Step 4.2)")


def test_health_reports_evaluation_loaded():
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["evaluation_loaded"] is True and h["points"] == len(app_module.DS.points)


def test_metrics_matches_json_and_hides_curves_by_default():
    r = client.get("/metrics")
    assert r.status_code == 200
    m = r.json()
    assert [x["key"] for x in m["models"]] == list(RAW["models"].keys())
    for row in m["models"]:
        src = RAW["models"][row["key"]]
        assert row["auc"] == src["auc"] and row["pr_auc"] == src["pr_auc"] and row["f1"] == src["f1"]
        assert "roc_curve" not in row
    assert m["baseline_formula"]["auc"] == RAW["baseline_formula"]["auc"]
    assert "roc_curve" not in m["baseline_formula"]


def test_metrics_include_curves():
    m = client.get("/metrics", params={"include_curves": True}).json()
    for row in m["models"]:
        c = row["roc_curve"]
        assert len(c["fpr"]) == len(c["tpr"]) > 10
        assert c["fpr"][0] == 0 and c["fpr"][-1] == 1 and c["tpr"][-1] == 1
    assert "roc_curve" in m["baseline_formula"]


def test_metrics_confusion_matrices_sum_to_locations():
    n = RAW["meta"]["n_locations"]
    for row in client.get("/metrics").json()["models"]:
        assert sum(row["confusion"].values()) == n


def test_metrics_labels_insample_as_not_validation():
    bv = client.get("/metrics").json()["band_validation"]
    assert bv["oof_xgb"]["is_independent_validation"] is True and bv["oof_xgb"]["evidence"] == "out_of_fold"
    assert bv["map_insample"]["is_independent_validation"] is False and bv["map_insample"]["evidence"] == "in_sample"
    assert bv["map_insample"]["note"]


def test_oof_band_rates_increase():
    rates = [b["high_fire_rate"] for b in client.get("/metrics").json()["band_validation"]["oof_xgb"]["bands"]]
    assert rates == sorted(rates) and len(rates) == 4


def test_backend_and_colab_band_counts_agree():
    """Consistency: Colab band sizes == backend /summary band counts, for every table."""
    counts = client.get("/summary").json()["band_counts"]
    bv = client.get("/metrics").json()["band_validation"]
    for key in ("oof_xgb", "map_insample"):
        assert {b["band"]: b["points"] for b in bv[key]["bands"]} == counts
    assert RAW["meta"]["n_locations"] == client.get("/summary").json()["total_points"]


def test_score_not_described_as_probability():
    i = client.get("/metrics").json()["interpretation"]
    if i is not None:
        assert i["score_is_calibrated_probability"] is False and i["score_is_daily_fire_probability"] is False
        assert i["score_name"] == "susceptibility score"


def test_shap_global_sorted_labelled_and_matches_json():
    s = client.get("/shap-global").json()
    feats = s["features"]
    vals = [f["mean_abs_shap"] for f in feats]
    assert vals == sorted(vals, reverse=True) and [f["rank"] for f in feats] == list(range(1, len(feats) + 1))
    assert {f["feature"]: f["mean_abs_shap"] for f in feats} == {r["feature"]: r["mean_abs_shap"] for r in RAW["shap_global"]}
    assert all(f["label"] for f in feats) and s["n_features"] == len(feats)
    assert abs(sum(f["share_of_total"] for f in feats) - 1) < 1e-2
    assert "causes" in " ".join(s["caveats"])


@needs_validation
def test_validation_endpoint_matches_json():
    r = client.get("/validation")
    assert r.status_code == 200
    v = r.json()
    for k in RAW["validation"]:
        assert k in v and v[k] == RAW["validation"][k]
    assert v["interpretation"]["score_is_calibrated_probability"] is False
    assert v["claims"]["supported"] and v["claims"]["not_supported"] and v["limitations"]


@needs_validation
def test_validation_bootstrap_is_complete():
    comps = client.get("/validation").json()["model_comparison_bootstrap"]["comparisons"]
    assert len(comps) == 12
    for c in comps:
        assert c["ci95_low"] <= c["ci95_high"]
        assert c["ci_includes_zero"] == (c["ci95_low"] <= 0 <= c["ci95_high"])


@needs_validation
def test_final_model_decision_consistent_with_rule():
    fm = client.get("/validation").json()["final_model"]
    comps = client.get("/validation").json()["model_comparison_bootstrap"]["comparisons"]
    pick = lambda m: next(c for c in comps if (c["first"], c["second"], c["metric"]) == ("rf", "xgb", m))
    both_excl = not pick("roc_auc")["ci_includes_zero"] and not pick("pr_auc")["ci_includes_zero"]
    assert fm["rf_xgb_distinguishable"] == both_excl
    assert fm["name"] == "XGBoost" or both_excl


def test_missing_file_gives_503_but_map_still_works(monkeypatch):
    monkeypatch.setattr(app_module, "EVAL", None)
    monkeypatch.setattr(app_module, "EVAL_ERROR", "FileNotFoundError: test")
    for path in ("/metrics", "/validation", "/shap-global"):
        assert client.get(path).status_code == 503
    assert client.get("/health").json()["evaluation_loaded"] is False
    assert client.get("/summary").status_code == 200 and client.get("/risk-map").status_code == 200


def test_validation_503_when_section_absent(monkeypatch):
    monkeypatch.setattr(app_module, "EVAL", {k: RAW[k] for k in app_module.EVAL_REQUIRED})
    assert client.get("/validation").status_code == 503
    assert client.get("/metrics").status_code == 200


def test_load_eval_rejects_incomplete_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"meta": {}}))
    with pytest.raises(ValueError):
        app_module.load_eval(bad)
