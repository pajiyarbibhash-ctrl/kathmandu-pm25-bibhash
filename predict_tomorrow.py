"""Predict tomorrow's PM2.5 in Kathmandu from the weather forecast."""
import joblib
import pandas as pd
import requests

COLUMNS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]

reply = requests.get("https://api.open-meteo.com/v1/forecast", params={
    "latitude": 27.7172, "longitude": 85.3240, "timezone": "Asia/Kathmandu",
    "forecast_days": 2, "hourly": ",".join(COLUMNS)}, timeout=60)
reply.raise_for_status()

data = pd.DataFrame(reply.json()["hourly"])
data["time"] = pd.to_datetime(data["time"])
data = data[data["time"].dt.date == data["time"].dt.date.max()].copy()  # tomorrow only
data["month"] = data["time"].dt.month
data["hour"] = data["time"].dt.hour

model = joblib.load("model.pkl")
data["pm2_5"] = model.predict(data[COLUMNS + ["month", "hour"]])

print("Prediction for", data["time"].iloc[0].date())
for row in data.itertuples():
    print(f"{row.hour:02d}:00   {row.pm2_5:.1f}")
print(f"Average PM2.5 for the day: {data['pm2_5'].mean():.1f} micrograms per cubic metre")
