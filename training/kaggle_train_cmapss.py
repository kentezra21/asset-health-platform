"""
C-MAPSS RUL training — paste this into a Kaggle notebook (one cell per section).

Setup on Kaggle:
  1. New Notebook -> Add Input -> search "NASA CMAPSS" (dataset: "NASA Turbofan
     Jet Engine Data Set" by behrad3d) -> Add.
  2. Paste sections below into cells and Run All.
  3. Download from the notebook Output tab:
       model_xgb.joblib, feature_cols.json, metrics.json, sim_data.csv
     Put the first two in this repo's models/ folder and sim_data.csv in data/.

IMPORTANT: the feature engineering here (SENSORS, WINDOW, rolling mean/std)
must stay identical to app/model.py. If you change one, change both.
"""

# %% [cell 1] Imports and config
import json
import glob
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Standard informative sensors for FD001 (the rest are near-constant)
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12",
           "s13", "s14", "s15", "s17", "s20", "s21"]
WINDOW = 5        # rolling window for mean/std features
RUL_CLIP = 125    # standard practice: clip early-life RUL to a plateau

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

# %% [cell 2] Load FD001 (path autodetected from the added Kaggle dataset)
train_path = glob.glob("/kaggle/input/**/train_FD001.txt", recursive=True)[0]
test_path = glob.glob("/kaggle/input/**/test_FD001.txt", recursive=True)[0]
rul_path = glob.glob("/kaggle/input/**/RUL_FD001.txt", recursive=True)[0]

train = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLS)
test = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLS)
true_rul = pd.read_csv(rul_path, header=None, names=["rul"])
print(f"train units: {train.unit.nunique()}, rows: {len(train)}")

# %% [cell 3] Targets and features
def add_rul(df):
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = (max_cycle - df["cycle"]).clip(upper=RUL_CLIP)
    return df

def make_features(df):
    """Rolling mean/std per sensor, per unit. MUST match app/model.py."""
    df = df.sort_values(["unit", "cycle"]).copy()
    for s in SENSORS:
        grp = df.groupby("unit")[s]
        df[f"{s}_rmean"] = grp.transform(
            lambda x: x.rolling(WINDOW, min_periods=1).mean())
        df[f"{s}_rstd"] = grp.transform(
            lambda x: x.rolling(WINDOW, min_periods=1).std().fillna(0.0))
    return df

train = make_features(add_rul(train))
feature_cols = SENSORS + [f"{s}_rmean" for s in SENSORS] + [f"{s}_rstd" for s in SENSORS]
X, y = train[feature_cols], train["rul"]

# %% [cell 4] Train and compare RF vs XGBoost (validation split by unit)
val_units = train["unit"].drop_duplicates().sample(frac=0.2, random_state=42)
val_mask = train["unit"].isin(val_units)
X_tr, y_tr, X_val, y_val = X[~val_mask], y[~val_mask], X[val_mask], y[val_mask]

models = {
    "random_forest": RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
    "xgboost": XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42),
}
metrics = {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    pred = m.predict(X_val)
    metrics[name] = {
        "mae": round(mean_absolute_error(y_val, pred), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_val, pred))), 2),
        "r2": round(r2_score(y_val, pred), 3),
    }
print(json.dumps(metrics, indent=2))

# %% [cell 5] Evaluate best model on the held-out test set (last cycle per unit)
best = models["xgboost"]
test_feat = make_features(test)
last = test_feat.groupby("unit").tail(1).sort_values("unit")
test_pred = best.predict(last[feature_cols])
test_true = true_rul["rul"].clip(upper=RUL_CLIP).values
metrics["xgboost_test"] = {
    "mae": round(mean_absolute_error(test_true, test_pred), 2),
    "rmse": round(float(np.sqrt(mean_squared_error(test_true, test_pred))), 2),
    "r2": round(r2_score(test_true, test_pred), 3),
}
print(json.dumps(metrics["xgboost_test"], indent=2))

# %% [cell 6] Export artifacts (download these from the Output tab)
joblib.dump(best, "model_xgb.joblib")
with open("feature_cols.json", "w") as f:
    json.dump({"feature_cols": feature_cols, "sensors": SENSORS,
               "window": WINDOW, "rul_clip": RUL_CLIP}, f, indent=2)
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Simulator data: raw test-set readings the app will replay as a live stream
test[COLS].to_csv("sim_data.csv", index=False)
print("Exported: model_xgb.joblib, feature_cols.json, metrics.json, sim_data.csv")
