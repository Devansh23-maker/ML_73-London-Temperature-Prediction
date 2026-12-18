"""API checks for ThermoCast."""

import pandas as pd
import requests

# 1. Load historical dataset
df = pd.read_csv(
    "data/london_temperature.csv",
    parse_dates=["date"]
)

# 2. Select prediction date
forecast_date = pd.Timestamp("2025-12-31")

# 3. Use only previous 365 days
history = (
    df[df["date"] < forecast_date]
    .sort_values("date")
    .tail(365)
    .copy()
)

assert len(history) == 365

# 4. Convert dates into JSON format
history["date"] = history["date"].dt.strftime(
    "%Y-%m-%d"
)

# 5. Prepare API request
payload = {
    "forecast_date": "2025-12-31",
    "history": history[
        ["date", "mean_temp"]
    ].to_dict(orient="records")
}

# 6. Send request to FastAPI
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload,
    timeout=30
)

# 7. Display results
print("Status Code:", response.status_code)
print("API Response:", response.json())

response.raise_for_status()

print("\nPASS: Prediction API request successful.")
