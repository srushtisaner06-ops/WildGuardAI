"""WildGuard AI backend.

Serves the saved step-5 predictions (risk_points.json). No model runs here:
the notebook did the training, this just reads the file and answers queries.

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

app = FastAPI(title="WildGuard AI", version="1.0",
              description="Spatial fire-susceptibility map (2021-2025 composite), not a daily forecast.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "points": len(DS.points)}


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


@app.get("/", include_in_schema=False)
def index():
    if DASHBOARD_PATH.exists():
        return FileResponse(DASHBOARD_PATH)
    return {"message": "WildGuard AI API. See /docs", "dashboard": "dashboard.html not found"}
