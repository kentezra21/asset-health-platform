"""Service layer — shared by the FastAPI endpoints and the Dash dashboard."""
from . import db, model, recommend


def ingest_reading(asset_id: str, cycle: int, data: dict) -> dict:
    """Store a sensor reading, run inference, update alerts.

    data: {"op1": ..., "op2": ..., "op3": ..., "s1": ..., ..., "s21": ...}
    """
    db.insert_reading(asset_id, cycle, data)

    if not model.is_ready():
        return {"asset_id": asset_id, "cycle": cycle, "status": "model_not_loaded"}

    history = db.get_history(asset_id)
    rul = model.predict_rul(history)
    status = model.status_from_rul(rul)
    rec = recommend.recommend(history, model.sensors(), status)

    prev_status = db.get_last_status(asset_id)
    db.insert_prediction(asset_id, cycle, rul, status, rec)

    # Alert only on transitions into a worse state
    if status in ("Warning", "Critical") and status != prev_status:
        db.insert_alert(asset_id, cycle, status,
                        f"{asset_id} entered {status} state "
                        f"(predicted RUL {rul:.0f} cycles). {rec['action']}.")

    return {"asset_id": asset_id, "cycle": cycle, "rul": round(rul, 1),
            "status": status, "recommendation": rec}


def fleet_overview() -> list[dict]:
    """All assets with their latest prediction, riskiest first."""
    return [
        {"asset_id": p["asset_id"], "cycle": p["cycle"], "rul": round(p["rul"], 1),
         "status": p["status"], "recommendation": p["recommendation"]}
        for p in db.get_latest_predictions()
    ]


def asset_detail(asset_id: str) -> dict:
    return {
        "asset_id": asset_id,
        "readings": db.get_history(asset_id),
        "predictions": db.get_prediction_history(asset_id),
    }


def active_alerts(limit=50) -> list[dict]:
    return db.get_alerts(limit)
