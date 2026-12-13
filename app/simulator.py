"""Replays C-MAPSS test data as a live sensor stream.

Reads data/sim_data.csv (exported by the Kaggle notebook), picks a handful of
engines, and feeds one cycle per asset every SIM_INTERVAL seconds through the
same ingest path a real sensor gateway would use. Engines are offset so they
degrade at different times — the fleet view stays interesting.
"""
import asyncio
import os
from pathlib import Path

import pandas as pd

from . import services

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sim_data.csv"
SIM_INTERVAL = float(os.environ.get("SIM_INTERVAL", "3"))
SIM_ASSETS = int(os.environ.get("SIM_ASSETS", "8"))
SENSOR_COLS = ["op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def available() -> bool:
    return DATA_PATH.exists()


async def run():
    df = pd.read_csv(DATA_PATH)
    # Pick the units with the longest histories so degradation is visible
    lengths = df.groupby("unit")["cycle"].max().sort_values(ascending=False)
    units = lengths.head(SIM_ASSETS).index.tolist()
    streams = {
        f"ASSET-{u:03d}": df[df["unit"] == u].sort_values("cycle").to_dict("records")
        for u in units
    }
    # Stagger start positions so assets are at different life stages
    positions = {aid: i * 7 for i, aid in enumerate(streams)}

    print(f"[simulator] streaming {len(streams)} assets every {SIM_INTERVAL}s")
    while True:
        for asset_id, rows in streams.items():
            pos = positions[asset_id]
            if pos >= len(rows):
                continue  # engine reached end of its recorded life
            row = rows[pos]
            data = {c: row[c] for c in SENSOR_COLS}
            services.ingest_reading(asset_id, int(row["cycle"]), data)
            positions[asset_id] = pos + 1
        await asyncio.sleep(SIM_INTERVAL)
