# Kathmandu PM2.5 Predictor
Estimates PM2.5 from weather, month and hour using a Random Forest.

Data: Open-Meteo weather archive and air quality API (CAMS modelled data), 2023-2025.


## Run
    python -m pip install -r requirements.txt
    python get_data.py
    python train_model.py
    python -m streamlit run app.py
