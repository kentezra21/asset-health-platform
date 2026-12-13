"""FastAPI entrypoint.

- REST API under /api (docs at /api/docs)
- Dash dashboard mounted at /
- Background simulator task (set SIM_ENABLED=0 to disable)

Run locally:  uvicorn app.main:app --reload
"""
import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from a2wsgi import WSGIMiddleware

from . import db, model, services, simulator

SIM_ENABLED = os.environ.get("SIM_ENABLED", "1") == "1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    ready = model.load_model()
    print(f"[startup] model loaded: {ready}")
    sim_task = None
    if SIM_ENABLED and simulator.available() and ready:
        sim_task = asyncio.create_task(simulator.run())
    elif SIM_ENABLED:
        print("[startup] simulator idle — missing model artifacts or data/sim_data.csv")
    yield
    if sim_task:
        sim_task.cancel()


app = FastAPI(title="Asset Health Monitoring Platform", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json")


class Reading(BaseModel):
    asset_id: str
    cycle: int
    data: dict[str, float]


@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": model.is_ready(),
            "simulator_data": simulator.available()}


@app.post("/api/ingest")
def ingest(reading: Reading):
    return services.ingest_reading(reading.asset_id, reading.cycle, reading.data)


@app.get("/api/assets")
def assets():
    return services.fleet_overview()


@app.get("/api/assets/{asset_id}")
def asset(asset_id: str):
    detail = services.asset_detail(asset_id)
    if not detail["readings"]:
        raise HTTPException(404, f"No data for {asset_id}")
    return detail


@app.get("/api/alerts")
def alerts():
    return services.active_alerts()


# Mount the Dash dashboard last, at the root
from dashboard.dash_app import create_dash_app  # noqa: E402

app.mount("/", WSGIMiddleware(create_dash_app().server))
