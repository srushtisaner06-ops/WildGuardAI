"""Makes a fake risk_points.json in the exact step-5 schema, so the backend can be
tested before the real file is available. NOT real data. Do not use in reports."""
import json, random, sys
random.seed(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10259
FEATS = [("ndvi","Vegetation greenness (NDVI)"),("ndmi","Vegetation moisture (NDMI)"),
         ("lst","Land surface temperature"),("w_gap","Air dryness (temp minus dewpoint)"),
         ("elevation","Elevation"),("slope","Slope"),("land_cover","Land cover type")]
pts = []
for i in range(N):
    p = round(random.betavariate(2, 3), 4)
    reasons = []
    for f, lab in random.sample(FEATS, 3):
        reasons.append({"feature": f, "label": lab, "value": "0.31",
                        "effect": random.choice(["raises", "lowers"]),
                        "shap": round(random.uniform(-1, 1), 3)})
    pts.append({"id": i, "lat": round(random.uniform(30.0, 31.0), 5),
                "lon": round(random.uniform(78.0, 79.2), 5), "prob": p,
                "band": "", "reasons": reasons})
ps = sorted(x["prob"] for x in pts)
q = [ps[int(len(ps)*f)] for f in (.5, .75, .9)]
for x in pts:
    x["band"] = "Low" if x["prob"] <= q[0] else "Moderate" if x["prob"] <= q[1] else "High" if x["prob"] <= q[2] else "Extreme"
json.dump({"meta": {"band_cutoffs_prob": q, "note": "SAMPLE DATA for testing only."}, "points": pts},
          open("risk_points.json", "w"))
print("wrote", N, "fake points")
