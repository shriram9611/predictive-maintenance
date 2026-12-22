# Predictive Maintenance

Uses machine learning on motor temperature, vibration and current to flag when maintenance is needed.

## Run
    python -m pip install -r requirements.txt
    python train.py
    python monitor.py

## Note
All sensor data is simulated, so the scores do not reflect performance on a real machine.
The live feed is also simulated. Real IoT hardware is not included.
