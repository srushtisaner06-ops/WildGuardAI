# WildGuard AI: backend + dashboard

## One-time setup
1. Python 3.10+ installed (`python --version`).
2. `cd backend`
3. `python -m venv venv`, then activate it
   (Windows: `venv\Scripts\activate`, Mac/Linux: `source venv/bin/activate`)
4. `pip install -r requirements.txt`

## Get the real data
In Colab, step 5 saved `risk_points.json` to Drive at
`WildGuardAI_Data/step3_outputs/risk_points.json`. Download it into this folder,
replacing the sample file. Do not edit the file by hand.

## Run
    uvicorn app:app --reload --port 8000
- Dashboard: http://localhost:8000
- API docs:  http://localhost:8000/docs

## Test
    python -m pytest -q

## Sample data
`python make_sample_json.py` writes a FAKE risk_points.json for testing only.
Never use its numbers anywhere.

## Endpoints
/risk-map (optional ?band= and ?min_prob=), /risk/{id}, /alerts (?limit=), /summary, /health
