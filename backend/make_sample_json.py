"""Makes FAKE risk_latest.json and evaluation_recent.json in the exact real schema, so the backend and
dashboard can be tried before the real files exist. Every number is invented. The files carry
is_sample=true and the dashboard shows a red SAMPLE DATA banner. Never use these numbers anywhere.

    python make_sample_json.py            # 10,259 locations
    python make_sample_json.py 500        # smaller
"""
import json
import random
import sys
from datetime import date, timedelta

random.seed(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10259
asof = date.today() - timedelta(days=1)
today = date.today()
FEATS = [("temp_7", "Air temperature, last 7 days", "31.2 °C"), ("gap_7", "Air dryness, last 7 days", "14.8 K"),
         ("rain_30", "Rain, last 30 days", "2 mm"), ("dry_days", "Days since rain", "41 days"),
         ("fire5_7", "Detections within 5 km, last 7 days", "6"), ("fire1_30", "Detections within 1 km, last 30 days", "2"),
         ("elevation", "Elevation", "1180 m"), ("slope", "Slope", "24°"), ("land_cover", "Land cover", "tree cover"),
         ("doy_sin", "Time of year", asof.strftime("%d %b"))]


def band(p, q):
    return "Low" if p <= q[0] else "Moderate" if p <= q[1] else "High" if p <= q[2] else "Extreme"


locs = [{"id": i, "lat": round(random.uniform(29.43, 30.31), 5), "lon": round(random.uniform(78.18, 80.06), 5)} for i in range(N)]
base = [random.betavariate(1.2, 12) for _ in range(N)]            # each location's own baseline
horizons = {}
for h, label, ws, we, scale in [("1d", "Today", today, today, 0.25), ("7d", "Next 7 days", today, today + timedelta(days=6), 1.0)]:
    probs = [round(min(0.99, b * scale * random.uniform(0.7, 1.4)), 5) for b in base]
    ps = sorted(probs)
    q = [round(ps[int(len(ps) * f)], 5) for f in (.5, .75, .9)]
    scores = []
    for i, p in enumerate(probs):
        rs = [{"feature": f, "label": lab, "value": val, "effect": random.choice(["raises", "lowers"]),
               "shap": round(random.uniform(-1, 1), 3)} for f, lab, val in random.sample(FEATS, 3)]
        scores.append({"id": i, "prob": p, "band": band(p, q), "reasons": rs})
    horizons[h] = {"label": label, "window_start": str(ws), "window_end": str(we), "band_cutoffs_prob": q, "scores": scores}

json.dump({"meta": {"as_of": str(asof), "generated_at": "SAMPLE", "weather_through": str(asof), "fires_through": str(asof),
                    "is_sample": True, "note": "SAMPLE DATA for testing only. Every number is invented."},
           "locations": locs, "horizons": horizons}, open("risk_latest.json", "w"))


def tbl(auc_model, cap_model):
    rows = [("old pattern (loc x season)", .62, .10, .08), ("recent-fire persistence", .56, .08, .06),
            ("XGB weather+season+terrain", auc_model - .01, cap_model - .01, .09), ("XGB + recent fire", auc_model, cap_model, .10)]
    return [{"model": m, "auc": a, "pr_auc": round(a / 5, 3), "auc_in_season": a - .02, "pr_auc_in_season": round(a / 4, 3),
             "top5pct_capture": c, "top5pct_capture_in_season": c - .02} for m, a, c, _ in rows]


def split(auc, cap, base_rate):
    return {"n_rows": 15000, "weeks_scored": 50, "base_rate": base_rate, "base_rate_in_season": base_rate * 2, "table": tbl(auc, cap),
            "calibration": {"mean_predicted": base_rate * .9, "actual": base_rate, "brier": .05, "brier_base_rate": .052},
            "bands": [{"band": b, "rows": 3750, "fire_rate": r} for b, r in zip(["Low", "Moderate", "High", "Extreme"], [base_rate * .5, base_rate * 1.2, base_rate * 2, base_rate * 3])]}


ev = {"meta": {"generated_at": "SAMPLE", "is_sample": True, "split": "SAMPLE: train to 2023, tune 2024, test 2025, check 2026",
               "season_months": [3, 4, 5, 6], "data_through": str(asof),
               "tasks": {"1d": "SAMPLE task text", "7d": "SAMPLE task text"}},
      "horizons": {h: {"tuned": {"plus_recent_fire": {"depth": 4, "best_iter": 100}}, "band_cutoffs": horizons[h]["band_cutoffs_prob"],
                       "test_2025": split(.7, .2, .06 if h == "7d" else .01), "live_2026": split(.7, .2, .06 if h == "7d" else .01),
                       "bootstrap_auc_gain_ci95": ({"vs_old_pattern": [-.01, .05], "vs_recent_fire": [.05, .12]} if h == "7d" else None)}
                   for h in ("1d", "7d")},
      "shap_global": {h: [{"feature": f, "label": l, "mean_abs_shap": round(random.uniform(.1, 1), 3)} for f, l, _ in FEATS] for h in ("1d", "7d")},
      "limitations": ["SAMPLE DATA: every number is invented."]}
json.dump(ev, open("evaluation_recent.json", "w"), indent=2)
print("wrote SAMPLE risk_latest.json and evaluation_recent.json,", N, "fake locations")
