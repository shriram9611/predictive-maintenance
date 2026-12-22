"""Train a model to spot a motor that is likely to need maintenance."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

def make_data(n=3000, seed=42):
    """Simulated sensor readings (replace with real sensor data)."""
    rng = np.random.default_rng(seed)
    wear = rng.uniform(0, 1, n)
    data = pd.DataFrame({
        "temperature_c": 55 + 35 * wear + rng.normal(0, 5, n),
        "vibration_mm_s": 2 + 6 * wear**2 + rng.normal(0, 0.6, n),
        "current_a": 10 + 4 * wear + rng.normal(0, 0.8, n),
    })
    data["needs_maintenance"] = (wear > 0.75).astype(int)
    return data

if __name__ == "__main__":
    data = make_data()
    data.to_csv("sensor_data.csv", index=False)
    X, y = data.drop(columns="needs_maintenance"), data["needs_maintenance"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test),
                                target_names=["healthy", "maintenance"]))
    joblib.dump(model, "model.joblib")
