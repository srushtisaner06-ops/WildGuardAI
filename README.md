# WildGuard AI (updated): fire risk for today and the next 7 days

Forest-fire risk for Nainital, Almora and Pauri Garhwal. For about 10,259 one-kilometre locations it shows
the chance of a satellite fire detection **today** and over the **next 7 days**, updated daily.

## What changed from the earlier project
- Old: a static map built from a 2021-2025 composite. It never changed, so it could not say anything about now.
- New: a model that reads the most recent weather and fires, and a daily refresh that writes a new `risk_latest.json`.
- Dashboard: Today / Next 7 days toggle, as-of banner, stale-data and SAMPLE warnings, per-location view of both windows,
  Model Evidence page (read from `evaluation_recent.json`), Explainable AI per window.
- Old files are kept in `legacy/` (not used).

## What the numbers mean
- "Chance" = estimated probability of at least one NASA satellite fire detection within 1 km during the window.
- The model reads the last complete day (as-of = yesterday). **Today** = the day after as-of. **Next 7 days** = today through today + 6.
- It does **not** use weather forecasts. The 7-day figure assumes recent conditions continue.
  A true "forecast for day +7" would need a separate model trained on forecast weather. That is not built.
- Not burned area, not fire spread, not a guarantee. Probabilities are only approximately calibrated.

## Files
- `notebooks/WildGuardAI_live_pipeline.ipynb`: Colab notebook. Trains the models, evaluates on unseen time, writes `backend_files.zip`.
- `backend/`: `app.py` (API), `dashboard.html`, `refresh.py` (daily update), `wg_features.py`, `wg_data.py`, tests.
- `backend/risk_latest.json` and `evaluation_recent.json`: **SAMPLE data with invented numbers**, so you can try the dashboard. The dashboard shows a red banner while they are in place.

## Setup (first time)
1. Get a free NASA FIRMS MAP_KEY: https://firms.modaps.eosdis.nasa.gov/api/map_key/
2. Open the notebook in Colab, add the Colab Secret `FIRMS_MAP_KEY`, keep your existing Drive data layout, Run all.
3. Download `backend_files.zip` and unzip it **into `backend/`**. It replaces the sample files and adds `artifacts/` (model files used by refresh.py).
4. Read the Model Evidence page first. If the model does not clearly beat the two baselines, do not rely on it.

## Run
```
cd backend
pip install -r requirements.txt
python -m uvicorn app:app --port 8000      # open http://localhost:8000
```

## Daily refresh
```
export FIRMS_MAP_KEY=your_key               # Windows: set FIRMS_MAP_KEY=your_key
python refresh.py
```
Schedule it once a day (cron or Task Scheduler). The API reloads the new file automatically, no restart.
refresh.py writes nothing and exits with an error if fire data is more than 3 days behind, weather has gaps, or the key is bad.
The dashboard shows a yellow warning if data is older than 2 days.

## Tests
`cd backend && python -m pytest -q` (API tests and refresh tests with mocked web calls).

## Known limits (read before use)
- Never run on real data in this build environment: no real evaluation numbers exist until you run the notebook. Expect a first-run hiccup with the Open-Meteo or FIRMS calls.
- No dated vegetation or moisture (NDVI/NDMI/LST); those layers are undated so they were left out to avoid leakage.
- Weather is coarse (ERA5, 0.25 degree, 26 cells), so nearby locations share weather.
- Newest fire data (NRT) can differ slightly from the final archive used for training.
- One test year (2025) plus a 2026 check. Fire seasons vary a lot.
- Open-Meteo free tier is for non-commercial use. A commercial deployment needs a paid plan or another weather source.
- Keep the FIRMS key out of the code and out of git.
