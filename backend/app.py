"""WildGuard AI backend (v2): fire risk for TODAY and the NEXT 7 DAYS.

Serves risk_latest.json (written daily by refresh.py or the training notebook) and
evaluation_recent.json (the model's test results). No model runs here.
The backend re-reads either file automatically when it changes, so a daily refresh
needs no restart.

Run:  uvicorn app:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
import json
import os
import threading
from datetime import date
from pathlib import Path
from typing import Callable, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = Path(__file__).parent
RISK_PATH = Path(os.environ.get("RISK_JSON", HERE / "risk_latest.json"))
EVAL_PATH = Path(os.environ.get("EVAL_JSON", HERE / "evaluation_recent.json"))
DASHBOARD_PATH = Path(os.environ.get("DASHBOARD_HTML", HERE / "dashboard.html"))
STALE_AFTER_DAYS = int(os.environ.get("STALE_AFTER_DAYS", "2"))

Band = Literal["Low", "Moderate", "High", "Extreme"]
Horizon = Literal["1d", "7d"]
BANDS: list[str] = ["Low", "Moderate", "High", "Extreme"]
HORIZONS: list[str] = ["1d", "7d"]

# Decision-support rule: band -> recommended action (shown in the click panel).
ACTIONS = {
    "Low": "Routine monitoring. No extra resources needed.",
    "Moderate": "Include in regular patrol rounds and keep watch on dry spells.",
    "High": "Increase patrol frequency and check water sources and access tracks.",
    "Extreme": "Pre-position crews and equipment, and alert the local forest office.",
}


def today() -> date:
    """Server date. WG_TODAY (YYYY-MM-DD) overrides it, for tests."""
    return date.fromisoformat(os.environ["WG_TODAY"]) if os.environ.get("WG_TODAY") else date.today()


# ---------------- data models (the schema of risk_latest.json) ----------------
class Reason(BaseModel):
    feature: str
    label: str
    value: str
    effect: Literal["raises", "lowers"]
    shap: float = 0.0


class Score(BaseModel):
    id: int
    prob: float
    band: Band
    reasons: list[Reason]


class Location(BaseModel):
    id: int
    lat: float
    lon: float


class HorizonData(BaseModel):
    label: str
    window_start: str
    window_end: str
    band_cutoffs_prob: list[float]
    scores: list[Score]


class Meta(BaseModel):
    as_of: str
    generated_at: str = ""
    weather_through: str = ""
    fires_through: str = ""
    is_sample: bool = False
    note: str = ""


class Dataset(BaseModel):
    meta: Meta
    locations: list[Location]
    horizons: dict[str, HorizonData]


class Loaded:
    """A validated dataset plus lookup tables."""

    def __init__(self, ds: Dataset):
        self.ds = ds
        self.loc = {l.id: l for l in ds.locations}
        self.score = {h: {s.id: s for s in hd.scores} for h, hd in ds.horizons.items()}


def load_dataset(path: Path = RISK_PATH) -> Loaded:
    """Load and validate. A malformed file fails here and is never served."""
    with open(path, encoding="utf-8") as f:
        ds = Dataset.model_validate(json.load(f))
    ids = [l.id for l in ds.locations]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate location ids")
    if not ds.horizons or not set(ds.horizons) <= set(HORIZONS):
        raise ValueError(f"horizons must be a non-empty subset of {HORIZONS}, got {list(ds.horizons)}")
    for h, hd in ds.horizons.items():
        if {s.id for s in hd.scores} != set(ids):
            raise ValueError(f"horizon {h}: scores do not cover exactly the listed locations")
        if len(hd.band_cutoffs_prob) != 3:
            raise ValueError(f"horizon {h}: need 3 band cutoffs")
    return Loaded(ds)


EVAL_REQUIRED = ["meta", "horizons", "shap_global", "limitations"]


def load_eval(path: Path = EVAL_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    missing = [k for k in EVAL_REQUIRED if k not in data]
    if missing:
        raise ValueError(f"evaluation_recent.json is missing sections: {missing}")
    return data


class FileStore:
    """Loads a file on first use and again whenever its modification time changes.
    A bad new file is rejected and the last good one keeps being served."""

    def __init__(self, path: Path, loader: Callable, name: str):
        self.path, self.loader, self.name = path, loader, name
        self.mtime, self.obj, self.error = None, None, None
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            try:
                m = self.path.stat().st_mtime
            except FileNotFoundError:
                self.error = f"{self.path.name} not found"
                if self.obj is None:
                    raise HTTPException(503, {"error": f"{self.name} is not available", "reason": self.error})
                return self.obj
            if m != self.mtime:
                try:
                    self.obj, self.mtime, self.error = self.loader(self.path), m, None
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.mtime = m                       # do not retry the same bad file on every request
                    if self.obj is None:
                        raise HTTPException(503, {"error": f"{self.name} could not be loaded", "reason": self.error})
            return self.obj


RISK = FileStore(RISK_PATH, load_dataset, "risk_latest.json")
EVAL = FileStore(EVAL_PATH, load_eval, "evaluation_recent.json")


def data() -> Loaded:
    return RISK.get()


def horizon_of(L: Loaded, h: str) -> HorizonData:
    if h not in L.ds.horizons:
        raise HTTPException(404, f"horizon {h} is not in the loaded data (available: {list(L.ds.horizons)})")
    return L.ds.horizons[h]


def freshness(meta: Meta) -> dict:
    age = (today() - date.fromisoformat(meta.as_of)).days
    return {"age_days": age, "stale": age > STALE_AFTER_DAYS}


app = FastAPI(title="WildGuard AI", version="2.0",
              description="Fire risk for today and the next 7 days: the chance of at least one satellite fire "
                          "detection within 1 km, estimated from recent weather, recent fires, season and terrain.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.get("/health")
def health():
    out = {"status": "ok", "risk_loaded": False, "evaluation_loaded": False}
    try:
        L = data()
        out.update(risk_loaded=True, points=len(L.ds.locations), as_of=L.ds.meta.as_of, is_sample=L.ds.meta.is_sample,
                   horizons=list(L.ds.horizons), **freshness(L.ds.meta))
    except HTTPException as e:
        out.update(status="degraded", risk_error=e.detail)
    try:
        EVAL.get()
        out["evaluation_loaded"] = True
    except HTTPException:
        pass
    if RISK.error:
        out["last_risk_error"] = RISK.error
    return out


@app.get("/forecast-info")
def forecast_info():
    """What the numbers are about: as-of date, the window each horizon covers, freshness, sample flag."""
    L = data()
    m = L.ds.meta
    return {**m.model_dump(), **freshness(m), "bands": BANDS, "actions": ACTIONS,
            "horizons": {h: {"label": hd.label, "window_start": hd.window_start, "window_end": hd.window_end,
                             "band_cutoffs_prob": hd.band_cutoffs_prob} for h, hd in L.ds.horizons.items()}}


@app.get("/risk-map")
def risk_map(horizon: Horizon = "7d", band: Optional[Band] = None, min_prob: float = Query(0.0, ge=0.0, le=1.0)):
    """Light version of every location for drawing the map (no reasons)."""
    L = data()
    hd = horizon_of(L, horizon)
    pts = [{"id": s.id, "lat": L.loc[s.id].lat, "lon": L.loc[s.id].lon, "prob": s.prob, "band": s.band}
           for s in hd.scores if (band is None or s.band == band) and s.prob >= min_prob]
    return {"horizon": horizon, "count": len(pts), "points": pts}


@app.get("/risk/{point_id}")
def risk_detail(point_id: int):
    """One location, both horizons, with the main reasons and suggested action for each."""
    L = data()
    loc = L.loc.get(point_id)
    if loc is None:
        raise HTTPException(404, f"No location with id {point_id}")
    hz = {}
    for h, hd in L.ds.horizons.items():
        s = L.score[h][point_id]
        hz[h] = {"label": hd.label, "window_start": hd.window_start, "window_end": hd.window_end,
                 "prob": s.prob, "band": s.band, "reasons": [r.model_dump() for r in s.reasons], "action": ACTIONS[s.band]}
    return {"id": point_id, "lat": loc.lat, "lon": loc.lon, "as_of": L.ds.meta.as_of, "horizons": hz}


@app.get("/alerts")
def alerts(horizon: Horizon = "7d", limit: int = Query(50, ge=1, le=500), band: Optional[Literal["High", "Extreme"]] = None):
    """Highest-risk locations first. Only High and Extreme appear here."""
    L = data()
    hd = horizon_of(L, horizon)
    wanted = {band} if band else {"High", "Extreme"}
    rows = sorted((s for s in hd.scores if s.band in wanted), key=lambda s: s.prob, reverse=True)
    return {"horizon": horizon, "window_start": hd.window_start, "window_end": hd.window_end,
            "total": len(rows), "returned": min(limit, len(rows)),
            "alerts": [{"id": s.id, "lat": L.loc[s.id].lat, "lon": L.loc[s.id].lon, "prob": s.prob, "band": s.band,
                        "top_reason": s.reasons[0].model_dump() if s.reasons else None, "action": ACTIONS[s.band]}
                       for s in rows[:limit]]}


@app.get("/summary")
def summary(horizon: Horizon = "7d"):
    L = data()
    hd = horizon_of(L, horizon)
    counts = {b: 0 for b in BANDS}
    for s in hd.scores:
        counts[s.band] += 1
    lats = [l.lat for l in L.ds.locations]
    lons = [l.lon for l in L.ds.locations]
    return {"horizon": horizon, "label": hd.label, "window_start": hd.window_start, "window_end": hd.window_end,
            "as_of": L.ds.meta.as_of, "total_points": len(L.ds.locations), "band_counts": counts,
            "band_cutoffs_prob": hd.band_cutoffs_prob, "note": L.ds.meta.note,
            "bounds": {"south": min(lats), "north": max(lats), "west": min(lons), "east": max(lons)}, "actions": ACTIONS}


@app.get("/evaluation")
def evaluation():
    """Test results: 2025 hold-out and the 2026 check, against baselines. Read from evaluation_recent.json."""
    return EVAL.get()


@app.get("/shap-global")
def shap_global(horizon: Horizon = "7d"):
    """Which inputs the model leans on most (mean |SHAP|, 2025 sample), largest first."""
    ev = EVAL.get()
    rows = sorted(ev["shap_global"].get(horizon, []), key=lambda r: r["mean_abs_shap"], reverse=True)
    if not rows:
        raise HTTPException(404, f"no SHAP summary for horizon {horizon}")
    total = sum(r["mean_abs_shap"] for r in rows)
    return {"horizon": horizon, "units": "mean absolute SHAP value, log-odds units of the model output", "n_features": len(rows),
            "features": [{"rank": i, "feature": r["feature"], "label": r.get("label", r["feature"]),
                          "mean_abs_shap": r["mean_abs_shap"],
                          "share_of_total": round(r["mean_abs_shap"] / total, 4) if total else None} for i, r in enumerate(rows, 1)],
            "caveats": ["Mean |SHAP| is the average size of an input's push on the model's output. It shows what the model "
                        "relies on, not what causes fires.",
                        "Computed on a sample of 2025 rows."]}


@app.get("/", include_in_schema=False)
def index():
    if DASHBOARD_PATH.exists():
        return FileResponse(DASHBOARD_PATH)
    return {"message": "WildGuard AI API. See /docs", "dashboard": "dashboard.html not found"}
