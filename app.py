
"""Step 3: the web app."""
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.pkl")

st.title("Kathmandu PM2.5 Predictor")
st.write("Enter the weather to estimate fine particle pollution (PM2.5).")

values = {
    "temperature_2m": st.slider("Temperature (°C)", -5.0, 40.0, 18.0),
    "relative_humidity_2m": st.slider("Humidity (%)", 0, 100, 70),
    "wind_speed_10m": st.slider("Wind speed (km/h)", 0.0, 30.0, 5.0),
    "precipitation": st.slider("Rain (mm in one hour)", 0.0, 30.0, 0.0),
        "month": st.selectbox("Month", range(1, 13),
        format_func=lambda m: ["January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"][m - 1]),
    "hour": st.selectbox("Time", range(24), index=8,
        format_func=lambda h: f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"),
}

result = model.predict(pd.DataFrame([values]))[0]
st.metric("Estimated PM2.5 (µg/m³)", round(float(result), 1))
st.caption("Learned from Open-Meteo modelled data, not station readings.")
import requests

if st.button("Predict tomorrow"):
    cols = list(values)[:4]
    reply = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": 27.7172, "longitude": 85.3240, "timezone": "Asia/Kathmandu",
        "forecast_days": 2, "hourly": ",".join(cols)}, timeout=60)
    reply.raise_for_status()
    day = pd.DataFrame(reply.json()["hourly"]).tail(24)
    time = pd.to_datetime(day["time"])
    day["month"] = time.dt.month
    day["hour"] = time.dt.hour
    day["PM2.5"] = model.predict(day[list(values)])
    st.metric(f"Average PM2.5 on {time.iloc[0].date()}", round(float(day["PM2.5"].mean()), 1))
    st.line_chart(day, x="hour", y="PM2.5")
    st.header("Pollution by season")

history = pd.read_csv("data.csv", parse_dates=["time"])
names = ["Winter (Dec-Feb)", "Spring (Mar-May)",
         "Summer (Jun-Aug)", "Autumn (Sep-Nov)"]
history["season"] = history["time"].dt.month.map(lambda m: names[(m % 12) // 3])
average = history.groupby("season")["pm2_5"].mean().reindex(names)

season = st.radio("Choose a season", names)
st.metric(f"Average PM2.5 in {season}", round(float(average[season]), 1))
st.bar_chart(average)
st.caption("Average of past modelled data, 2023-2025. This is not a forecast.")
pm = float(model.predict(pd.DataFrame([values]))[0])

if pm <= 9:
    color, text = "#2e9e44", "Good air. Enjoy outdoors."
elif pm <= 35.4:
    color, text = "#d4a000", "Moderate air. Sensitive people take care."
elif pm <= 55.4:
    color, text = "#e8710a", "Unhealthy for sensitive groups."
else:
    color, text = "#d32f2f", "Unhealthy air. Wear a mask outside."

st.markdown(f"""
<style>
.stApp {{ background-color: {color}18; }}
[data-testid="stSlider"] [role="slider"] {{ background-color: {color}; }}
.air-box {{
    position: fixed; left: 20px; bottom: 20px; z-index: 999;
    background: {color}; color: white; padding: 16px 22px;
    border-radius: 14px; font-size: 18px; transition: 0.5s;
}}
</style>
<div class="air-box"><b>PM2.5: {pm:.1f}</b><br>{text}</div>
""", unsafe_allow_html=True)
