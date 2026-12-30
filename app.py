
"""Kathmandu PM2.5 Predictor web app."""
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

model = joblib.load("model.pkl")
WEATHER = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
SEASONS = ["Winter (Dec-Feb)", "Spring (Mar-May)", "Summer (Jun-Aug)", "Autumn (Sep-Nov)"]


def show_card(pm, title):
    """Air quality card. The index is worked out from PM2.5 only (US AQI scale)."""
    aqi = round(float(np.interp(pm, [0, 9, 35.4, 55.4, 125.4, 225.4, 325.4],
                                    [0, 50, 100, 150, 200, 300, 500])))
    levels = [(50, "Good", "Enjoy outdoor activities"),
              (100, "Moderate", "Very sensitive people should take care"),
              (150, "Unhealthy for sensitive groups", "Sensitive groups should take precautions"),
              (200, "Unhealthy", "Reduce outdoor activity"),
              (300, "Very unhealthy", "Avoid outdoor exercise"),
              (500, "Hazardous", "Stay indoors")]
    label, advice = next((name, tip) for top, name, tip in levels if aqi <= top)
    color = ["#2e9e44", "#c99700", "#e8710a", "#d32f2f", "#7b1fa2", "#7e0023"][
        [name for _, name, _ in levels].index(label)]
    st.markdown(
        f'<div class="card" style="background:linear-gradient(135deg,{color},{color}bb)">'
        f'<div>{title}</div>'
        f'<div><span class="big">{pm:.1f}</span> PM2.5 (µg/m³)</div>'
        f'<div style="font-size:20px">AQI {aqi} · {label}</div>'
        '<div class="bar">'
        f'<div class="dot" style="left:{aqi / 5}%"></div></div>'
        f'<div>{advice}</div>'
        '</div>', unsafe_allow_html=True)


def predict_day(date):
    """Get the weather for one date and predict PM2.5 for each hour."""
    today = pd.Timestamp.now(tz="Asia/Kathmandu").date()
    site = "api.open-meteo.com/v1/forecast"
    if date < today - pd.Timedelta(days=10):
        site = "archive-api.open-meteo.com/v1/archive"
    reply = requests.get("https://" + site, params={
        "latitude": 27.7172, "longitude": 85.3240, "timezone": "Asia/Kathmandu",
        "start_date": date, "end_date": date, "hourly": ",".join(WEATHER)}, timeout=60)
    reply.raise_for_status()
    day = pd.DataFrame(reply.json()["hourly"])
    day["month"] = date.month
    day["hour"] = range(24)
    day["PM2.5"] = model.predict(day[WEATHER + ["month", "hour"]])
    return day


st.set_page_config(page_title="Kathmandu Air", page_icon="🌤️")
st.markdown("""
<style>
.stApp { background: linear-gradient(180deg, #e3f2fd, #ffffff 60%); color: #1f2937; }
h1 { text-align: center; color: #0d47a1; }
.stApp label, .stApp [data-testid="stWidgetLabel"] p { color: #1f2937; }
.card { color: white; padding: 22px; border-radius: 20px; margin-bottom: 18px;
        box-shadow: 0 8px 20px rgba(0,0,0,.18); }
.big { font-size: 120px; line-height: 1.1; font-weight: 800; margin-right: 10px; }
.bar { position: relative; height: 10px; border-radius: 5px; margin: 8px 0 14px;
       background: linear-gradient(90deg, #4caf50, #ffeb3b, #ff9800, #f44336, #9c27b0, #7e0023); }
.dot { position: absolute; top: -6px; width: 16px; height: 16px; margin-left: -11px;
       border-radius: 50%; background: white; border: 3px solid #222; }
.stTabs [data-baseweb="tab-list"] { justify-content: center; gap: 24px; }
.stButton button { width: 100%; border-radius: 12px; background: #0d47a1; color: white; }
.stButton button p { color: white; }
[data-testid="stWidgetLabel"] p { font-size: 22px !important; font-weight: 700; }
[data-testid="stSlider"] [role="group"] > div:first-child > div:first-child {
    height: 14px !important; border-radius: 7px !important;
    background: linear-gradient(90deg, #00d232, #a8cc10, #dccfa8, #e5b3ba, #d9b8e0) !important; }
[data-testid="stSlider"] [role="group"] > div:first-child > div:nth-child(2) {
    width: 32px !important; height: 32px !important; border-radius: 50% !important;
    background: white !important; border: 4px solid #000 !important; box-sizing: border-box; }
[data-testid="stSliderThumbValue"] p { font-size: 22px; font-weight: 700; color: #111; }
[data-testid="stSliderThumbValue"] { transform: translateY(-16px); }
[data-testid="stSlider"] [data-testid="stWidgetLabel"] { margin-bottom: 28px; }
[data-baseweb="select"] { font-size: 20px; }
</style>
""", unsafe_allow_html=True)
st.title("🌤️ Kathmandu PM2.5 Predictor")
tab1, tab2, tab3 = st.tabs(["Try weather", "Pick a date", "Seasons"])

with tab1:
    card = st.container()
    left, right = st.columns(2)
    values = {
        "temperature_2m": left.slider("🌡️ Temperature (°C)", -5.0, 40.0, 18.0),
        "relative_humidity_2m": right.slider("💧 Humidity (%)", 0, 100, 70),
        "wind_speed_10m": left.slider("🌬️ Wind speed (km/h)", 0.0, 30.0, 5.0),
        "precipitation": right.slider("🌧️ Rain (mm in one hour)", 0.0, 30.0, 0.0),
        "month": left.selectbox("📅 Month", range(1, 13), format_func=lambda m: MONTHS[m - 1]),
        "hour": right.selectbox("🕗 Time", range(24), index=8,
                                format_func=lambda h: f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"),
    }
    pm = model.predict(pd.DataFrame([values]))[0]
    with card:
        show_card(pm, "Estimate for your choices")

with tab2:
    today = pd.Timestamp.now(tz="Asia/Kathmandu").date()
    picked = st.date_input("Choose a date (starts at tomorrow)", today + pd.Timedelta(days=1),
                           min_value=pd.Timestamp("2023-01-01").date(),
                           max_value=today + pd.Timedelta(days=14))
    if st.button("Predict"):
        day = predict_day(picked)
        show_card(day["PM2.5"].mean(), f"Average for {picked}")
        st.line_chart(day, x="hour", y="PM2.5")

with tab3:
    history = pd.read_csv("data.csv", parse_dates=["time"])
    history["season"] = history["time"].dt.month.map(lambda m: SEASONS[(m % 12) // 3])
    average = history.groupby("season")["pm2_5"].mean().reindex(SEASONS)
    season = st.radio("Choose a season", SEASONS)
    show_card(average[season], f"Past average, {season}")
    st.bar_chart(average.rename(lambda n: n.split()[0]), color="#1565c0")

st.caption("Uses Open-Meteo modelled data, not station readings. AQI is based on PM2.5 only.")
