"""Imitate a live IoT sensor feed from a motor that is slowly wearing out."""
import time
import joblib
import numpy as np
import pandas as pd

model = joblib.load("model.joblib")
rng = np.random.default_rng(1)

for step, wear in enumerate(np.linspace(0.1, 1.0, 15), start=1):
    reading = pd.DataFrame([{
        "temperature_c": 55 + 35 * wear + rng.normal(0, 2),
        "vibration_mm_s": 2 + 6 * wear**2 + rng.normal(0, 0.3),
        "current_a": 10 + 4 * wear + rng.normal(0, 0.4),
    }])
    risk = model.predict_proba(reading)[0, 1]
    r = reading.iloc[0]
    status = "ALERT: schedule maintenance" if risk > 0.5 else "OK"
    print(f"{step:2d} | {r.temperature_c:5.1f} C | {r.vibration_mm_s:4.1f} mm/s | "
          f"{r.current_a:4.1f} A | risk {risk:4.0%} | {status}")
    time.sleep(0.5)
