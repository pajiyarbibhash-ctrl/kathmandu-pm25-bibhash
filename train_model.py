"""Step 2: train on 2023-2024, test on 2025."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

FEATURES = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
            "precipitation", "month", "hour"]

data = pd.read_csv("data.csv", parse_dates=["time"])
data["month"] = data["time"].dt.month
data["hour"] = data["time"].dt.hour

train = data[data["time"] < "2025-01-01"]
test = data[data["time"] >= "2025-01-01"]

model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)
model.fit(train[FEATURES], train["pm2_5"])

predicted = model.predict(test[FEATURES])
print("Average error (MAE):", round(mean_absolute_error(test["pm2_5"], predicted), 1))
print("R2 score:", round(r2_score(test["pm2_5"], predicted), 2))

joblib.dump(model, "model.pkl", compress=3)
print("Saved model.pkl")
