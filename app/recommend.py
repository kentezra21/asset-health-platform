"""Rule-based maintenance recommendations.

Finds the sensor that has drifted most from the asset's own baseline
(early readings) and maps it to a plausible issue + action. This layer is
what turns "RUL = 25" into something a maintenance team can act on.
"""
import pandas as pd

# C-MAPSS sensor id -> (physical meaning, likely issue, suggested action)
SENSOR_ACTIONS = {
    "s2":  ("LPC outlet temperature", "Compressor temperature drift", "Inspect low-pressure compressor and cooling flow"),
    "s3":  ("HPC outlet temperature", "High-pressure section overheating", "Check HPC blades and cooling bleed"),
    "s4":  ("LPT outlet temperature", "Turbine exhaust temperature rise", "Inspect low-pressure turbine for wear"),
    "s7":  ("HPC outlet pressure", "Compressor pressure loss", "Check for compressor fouling or leakage"),
    "s8":  ("Physical fan speed", "Fan speed deviation", "Inspect fan assembly and bearings"),
    "s9":  ("Physical core speed", "Core speed deviation", "Inspect core shaft and bearings"),
    "s11": ("Static HPC outlet pressure", "Static pressure drift", "Verify pressure sensors and seals"),
    "s12": ("Fuel flow ratio", "Fuel flow inefficiency", "Inspect fuel metering and injectors"),
    "s13": ("Corrected fan speed", "Corrected fan speed drift", "Inspect fan and recalibrate"),
    "s14": ("Corrected core speed", "Corrected core speed drift", "Inspect core rotor condition"),
    "s15": ("Bypass ratio", "Bypass ratio shift", "Check bypass duct and fan performance"),
    "s17": ("Bleed enthalpy", "Bleed system degradation", "Inspect bleed valves"),
    "s20": ("HPT coolant bleed", "Turbine cooling degradation", "Inspect HPT cooling passages"),
    "s21": ("LPT coolant bleed", "Turbine cooling degradation", "Inspect LPT cooling passages"),
}

PRIORITY = {"Critical": "High", "Warning": "Medium", "Healthy": "Low"}


def recommend(history: list[dict], sensors: list[str], status: str) -> dict:
    """Return {issue, action, priority, driver} for one asset."""
    if status == "Healthy" or len(history) < 20:
        return {"issue": "No abnormal trend", "action": "Continue routine monitoring",
                "priority": PRIORITY.get(status, "Low"), "driver": None}

    df = pd.DataFrame(history)
    baseline = df.head(15)
    recent = df.tail(10)

    # z-shift: how far recent mean moved from baseline, in baseline stds
    drift = {}
    for s in sensors:
        std = baseline[s].std()
        if not std or pd.isna(std):
            continue
        drift[s] = abs(recent[s].mean() - baseline[s].mean()) / std
    if not drift:
        return {"issue": "Degradation detected", "action": "Schedule general inspection",
                "priority": PRIORITY[status], "driver": None}

    top = max(drift, key=drift.get)
    meaning, issue, action = SENSOR_ACTIONS.get(
        top, ("Sensor " + top, "Abnormal sensor trend", "Schedule general inspection"))
    return {"issue": issue, "action": action,
            "priority": PRIORITY[status], "driver": f"{top} ({meaning})"}
