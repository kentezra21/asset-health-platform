"""Model loading and RUL inference.

Feature engineering here MUST match training/kaggle_train_cmapss.py.
The source of truth for sensors/window is models/feature_cols.json,
exported by the training notebook.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Health thresholds in predicted remaining cycles
WARNING_BELOW = 50
CRITICAL_BELOW = 20

_model = None
_meta = None


def load_model():
    """Load artifacts if present. Returns True if the model is ready."""
    global _model, _meta
    model_path = MODELS_DIR / "model_xgb.joblib"
    meta_path = MODELS_DIR / "feature_cols.json"
    if not model_path.exists() or not meta_path.exists():
        return False
    _model = joblib.load(model_path)
    _meta = json.loads(meta_path.read_text())
    return True


def is_ready():
    return _model is not None


def sensors():
    return _meta["sensors"] if _meta else []


def make_features(history: list[dict]) -> pd.DataFrame:
    """history: readings for ONE asset, oldest first. Mirrors training exactly."""
    df = pd.DataFrame(history).sort_values("cycle")
    w = _meta["window"]
    for s in _meta["sensors"]:
        df[f"{s}_rmean"] = df[s].rolling(w, min_periods=1).mean()
        df[f"{s}_rstd"] = df[s].rolling(w, min_periods=1).std().fillna(0.0)
    return df


def predict_rul(history: list[dict]) -> float:
    """Predict RUL (in cycles) from an asset's reading history."""
    if not is_ready():
        raise RuntimeError(
            "Model not loaded. Run the Kaggle training notebook and place "
            "model_xgb.joblib + feature_cols.json in models/.")
    feats = make_features(history)
    latest = feats.iloc[[-1]][_meta["feature_cols"]]
    return float(_model.predict(latest)[0])


def status_from_rul(rul: float) -> str:
    if rul < CRITICAL_BELOW:
        return "Critical"
    if rul < WARNING_BELOW:
        return "Warning"
    return "Healthy"
