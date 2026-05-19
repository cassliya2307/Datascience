import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from model import run_pipeline

st.title("Housing Dashboard")

data = pd.read_csv(r"\Users\DELL\Downloads\housing.csv\housing.csv")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "real_estate_model.pkl")


if not os.path.exists(MODEL_PATH):
    st.write("Training model, please wait...")
    run_pipeline(data)
    st.write("Model trained and saved!")


model = joblib.load(MODEL_PATH)


st.subheader("Prediction")

longitude = st.number_input("Longitude", value=-119.57)
latitude = st.number_input("Latitude", value=35.63)
housing_median_age = st.number_input("Housing Median Age", min_value=0.0, value=29.0)
total_rooms = st.number_input("Total Rooms", min_value=0.0, value=2127.0)
total_bedrooms = st.number_input("Total Bedrooms", min_value=0.0, value=435.0)
population = st.number_input("Population", min_value=0.0, value=1166.0)
households = st.number_input("Households", min_value=0.0, value=409.0)
median_income = st.number_input("Median Income", min_value=0.0, value=3.53)
ocean_proximity = st.selectbox("Ocean Proximity", options=["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"])


if st.button("Predict"):
    sample = pd.DataFrame({
        "longitude": [longitude],
        "latitude": [latitude],
        "housing_median_age": [housing_median_age],
        "total_rooms": [total_rooms],
        "total_bedrooms": [total_bedrooms],
        "population": [population],
        "households": [households],
        "median_income": [median_income],
        "ocean_proximity": [ocean_proximity]
    })

    prediction = model.predict(sample)
    st.success(f"Predicted House Value: ${prediction[0]:,.2f}")