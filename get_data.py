"""Step 1: download hourly Kathmandu weather and PM2.5 from Open-Meteo."""
import pandas as pd
import requests

PLACE = {"latitude": 27.7172, "longitude": 85.3240, "timezone": "Asia/Kathmandu",
         "start_date": "2023-01-01", "end_date": "2025-12-31"}


def download(url, columns):
    reply = requests.get(url, params={**PLACE, "hourly": columns}, timeout=120)
    reply.raise_for_status()
    return pd.DataFrame(reply.json()["hourly"])


weather = download("https://archive-api.open-meteo.com/v1/archive",
                   "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation")
air = download("https://air-quality-api.open-meteo.com/v1/air-quality", "pm2_5")

data = weather.merge(air, on="time").dropna()
data.to_csv("data.csv", index=False)
print("Saved", len(data), "rows to data.csv")
