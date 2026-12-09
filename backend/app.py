"""WildGuard AI backend.

Serves the saved step-5 predictions (risk_points.json) and the saved model
evaluation (evaluation_results.json). No model runs here: the notebook did the
training and evaluation, this just reads the files and answers queries.

Run:  uvicorn app:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
import json
import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = Path(__file__).parent
DATA_PATH = Path(os.environ.get("RISK_JSON", HERE / "risk_points.json"))
DASHBOARD_PATH = Path(os.environ.get("DASHBOARD_HTML", HERE / "dashboard.html"))
EVAL_PATH = Path(os.environ.get("EVAL_JSON", HERE / "evaluation_results.json"))

Band = Literal["Low", "Moderate", "High", "Extreme"]
BANDS: list[str] = ["Low", "Moderate", "High", "Extreme"]

# Decision-support rule: band -> recommended action (shown in the click panel).
ACTIONS = {
    "Low": "Routine monitoring. No extra resources needed.",
    "Moderate": "Include in regular patrol rounds and keep watch on dry spells.",
    "High": "Increase patrol frequency and check water sources and access tracks.",
    "Extreme": "Pre-position crews and equipment, and alert the local forest office.",
}


class Reason(BaseModel):
    feature: str
    label: str
    value: str
    effect: Literal["raises", "lowers"]
    shap: float


class Point(BaseModel):
    id: int
    lat: float
    lon: float
    prob: float
    band: Band
    reasons: list[Reason]


class Meta(BaseModel):
    band_cutoffs_prob: list[float]
    note: str


class Dataset(BaseModel):
    meta: Meta
    points: list[Point]


def load_dataset(path: Path = DATA_PATH) -> Dataset:
    """Load and validate the JSON. A malformed file fails here, at startup."""
    with open(path, encoding="utf-8") as f:
        ds = Dataset.model_validate(json.load(f))
    ids = [p.id for p in ds.points]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in risk_points.json")
    return ds


DS = load_dataset()
BY_ID = {p.id: p for p in DS.points}

# Friendly feature names, taken from the labels already stored in risk_points.json.
FEATURE_LABELS: dict[str, str] = {}
for _p in DS.points:
    for _r in _p.reasons:
        FEATURE_LABELS.setdefault(_r.feature, _r.label)

# ---- Model evaluation (evaluation_results.json), read-only -------------------
# Every number served by /metrics, /validation and /shap-global comes from this
# file. If it is missing or malformed, only those three endpoints return 503;
# the map, alerts and summary endpoints keep working.
EVAL_REQUIRED = ["meta", "models", "baseline_formula", "band_validation_oof_xgb",
                 "band_validation_formula", "band_validation_map_INSAMPLE",
                 "band_validation_map_INSAMPLE_note", "shap_global"]


def load_eval(path: Path = EVAL_PATH) -> dict:
    """Load evaluation_results.json and check the sections the API relies on."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    missing = [k for k in EVAL_REQUIRED if k not in data]
    if missing:
        raise ValueError(f"evaluation_results.json is missing sections: {missing}")
    return data


try:
    EVAL: Optional[dict] = load_eval()
    EVAL_ERROR: Optional[str] = None
except Exception as exc:  # keep the rest of the API alive
    EVAL, EVAL_ERROR = None, f"{type(exc).__name__}: {exc}"


def get_eval(*extra_sections: str) -> dict:
    if EVAL is None:
        raise HTTPException(503, {"error": "evaluation_results.json could not be loaded",
                                  "reason": EVAL_ERROR})
    missing = [k for k in extra_sections if k not in EVAL]
    if missing:
        raise HTTPException(503, {"error": "evaluation_results.json lacks required sections",
                                  "missing": missing})
    return EVAL

app = FastAPI(title="WildGuard AI", version="1.1",
              description="Spatial fire-susceptibility map (2021-2025 composite), not a daily forecast.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "points": len(DS.points), "evaluation_loaded": EVAL is not None}


@app.get("/risk-map")
def risk_map(band: Optional[Band] = None,
             min_prob: float = Query(0.0, ge=0.0, le=1.0)):
    """Light version of every point for drawing the map (no reasons)."""
    pts = [p for p in DS.points
           if (band is None or p.band == band) and p.prob >= min_prob]
    return {"count": len(pts),
            "points": [{"id": p.id, "lat": p.lat, "lon": p.lon,
                        "prob": p.prob, "band": p.band} for p in pts]}


@app.get("/risk/{point_id}")
def risk_detail(point_id: int):
    p = BY_ID.get(point_id)
    if p is None:
        raise HTTPException(404, f"No location with id {point_id}")
    return {**p.model_dump(), "action": ACTIONS[p.band]}


@app.get("/alerts")
def alerts(limit: int = Query(50, ge=1, le=500),
           band: Optional[Literal["High", "Extreme"]] = None):
    """Highest-risk locations first. Only High and Extreme appear here."""
    wanted = {band} if band else {"High", "Extreme"}
    top = sorted((p for p in DS.points if p.band in wanted),
                 key=lambda p: p.prob, reverse=True)
    total = sum(1 for p in DS.points if p.band in wanted)
    return {"total": total, "returned": min(limit, total),
            "alerts": [{"id": p.id, "lat": p.lat, "lon": p.lon, "prob": p.prob,
                        "band": p.band, "top_reason": p.reasons[0].model_dump() if p.reasons else None,
                        "action": ACTIONS[p.band]} for p in top[:limit]]}


@app.get("/summary")
def summary():
    counts = {b: 0 for b in BANDS}
    for p in DS.points:
        counts[p.band] += 1
    lats = [p.lat for p in DS.points]
    lons = [p.lon for p in DS.points]
    return {"total_points": len(DS.points), "band_counts": counts,
            "band_cutoffs_prob": DS.meta.band_cutoffs_prob, "note": DS.meta.note,
            "bounds": {"south": min(lats), "north": max(lats),
                       "west": min(lons), "east": max(lons)},
            "actions": ACTIONS}


@app.get("/metrics")
def metrics(include_curves: bool = False):
    """Out-of-fold model comparison. ROC curve points are omitted unless include_curves=true."""
    ev = get_eval()
    keep = lambda d: {k: v for k, v in d.items() if include_curves or k != "roc_curve"}
    return {
        "meta": ev["meta"],
        "interpretation": ev.get("interpretation"),
        "selected_model": ev.get("validation", {}).get("final_model", {}).get("name"),
        "models": [{"key": k, **keep(m)} for k, m in ev["models"].items()],
        "baseline_formula": keep(ev["baseline_formula"]),
        "band_validation": {
            "oof_xgb": {"evidence": "out_of_fold", "is_independent_validation": True,
                        "bands": ev["band_validation_oof_xgb"]},
            "formula": {"evidence": "fixed_rule_no_fitting", "is_independent_validation": True,
                        "bands": ev["band_validation_formula"]},
            "map_insample": {"evidence": "in_sample", "is_independent_validation": False,
                             "note": ev["band_validation_map_INSAMPLE_note"],
                             "bands": ev["band_validation_map_INSAMPLE"]},
        },
    }


@app.get("/validation")
def validation():
    """Phase 3 scientific validation: bootstrap comparison, spatial CV, temporal check, limitations."""
    ev = get_eval("validation", "interpretation")
    return {"interpretation": ev["interpretation"], **ev["validation"]}


@app.get("/shap-global")
def shap_global():
    """Global feature importance (mean |SHAP|) of the deployed model, largest first."""
    ev = get_eval()
    rows = sorted(ev["shap_global"], key=lambda r: r["mean_abs_shap"], reverse=True)
    total = sum(r["mean_abs_shap"] for r in rows)
    n_cells = ev.get("validation", {}).get("spatial_cv", {}).get("n_weather_cells")
    caveats = ["Mean |SHAP| is the average size of a feature's push on the model's output across all "
               "locations. It shows what the model relies on, not what causes fires.",
               "Computed from the model fitted on all locations (in-sample); it explains the model, "
               "it is not a validation result."]
    if n_cells:
        caveats.append(f"Weather features take only {n_cells} distinct regional values, so they act "
                       "as regional context rather than evidence of weather mechanisms.")
    return {"model": ev.get("validation", {}).get("final_model", {}).get("name"),
            "units": "mean absolute SHAP value, log-odds units of the model output",
            "n_features": len(rows),
            "features": [{"rank": i, "feature": r["feature"],
                          "label": FEATURE_LABELS.get(r["feature"], r["feature"]),
                          "mean_abs_shap": r["mean_abs_shap"],
                          "share_of_total": round(r["mean_abs_shap"] / total, 4) if total else None}
                         for i, r in enumerate(rows, 1)],
            "caveats": caveats}


@app.get("/", include_in_schema=False)
def index():
    if DASHBOARD_PATH.exists():
        return FileResponse(DASHBOARD_PATH)
    return {"message": "WildGuard AI API. See /docs", "dashboard": "dashboard.html not found"}
