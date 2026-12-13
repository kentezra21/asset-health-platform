# Industrial Asset Health Monitoring Platform

Predictive maintenance system: estimates Remaining Useful Life (RUL) of
industrial assets from streaming sensor data, ranks a fleet by failure risk,
and generates alerts with maintenance recommendations.

Trained on the NASA C-MAPSS turbofan benchmark. XGBoost model served through a
FastAPI backend with a live Dash dashboard, packaged in a single Docker container.

```
Simulated sensor stream ──> FastAPI (/api) ──> SQLite ──> Dash dashboard (/)
                              │
                              └── XGBoost RUL model + rule-based recommendations
```

## 1. Train the model (Kaggle — free compute)

1. On kaggle.com: **New Notebook** → *Add Input* → search **"NASA CMAPSS"**
   (NASA Turbofan Jet Engine Data Set) → Add.
2. Paste the sections of [training/kaggle_train_cmapss.py](training/kaggle_train_cmapss.py)
   into cells and **Run All**.
3. From the notebook **Output** tab download and place locally:
   - `model_xgb.joblib` → `models/`
   - `feature_cols.json` → `models/`
   - `sim_data.csv` → `data/`
   - `metrics.json` → keep for the README/CV metrics table

## 2. Run locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

- Dashboard: http://localhost:8000/
- API docs:  http://localhost:8000/api/docs

The app boots without model artifacts (dashboard shows a warning banner);
the simulator starts automatically once `models/` and `data/sim_data.csv`
are in place. Env vars: `SIM_ENABLED` (default 1), `SIM_INTERVAL` seconds
(default 3), `SIM_ASSETS` (default 8).

## 3. Run with Docker

```
docker build -t asset-health .
docker run -p 8000:8000 asset-health
```

## API

| Endpoint | Description |
|---|---|
| `POST /api/ingest` | Ingest a sensor reading; returns prediction + status |
| `GET /api/assets` | Fleet overview, ranked by risk |
| `GET /api/assets/{id}` | Reading + prediction history for one asset |
| `GET /api/alerts` | Recent alerts |
| `GET /api/health` | Service status |

## Status classification

| Predicted RUL | Status |
|---|---|
| > 50 cycles | Healthy |
| 20–50 cycles | Warning |
| < 20 cycles | Critical (alert fired) |

Alerts fire on state transitions and include a rule-based recommendation
(the sensor drifting furthest from the asset's own baseline is mapped to a
suggested inspection action).
