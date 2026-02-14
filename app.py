import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

# -----------------------------------
# Page Configuration
# -----------------------------------
st.set_page_config(
    page_title="Flight Ticket Price Prediction",
    page_icon="✈️",
    layout="centered"
)

# -----------------------------------
# Background Image Function
# -----------------------------------
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Set background
set_bg("fly.jpg")

# -----------------------------------
# Load Model & Columns
# -----------------------------------
model = joblib.load("decision_tree_model.pkl")
training_columns = joblib.load("training_columns.pkl")

# -----------------------------------
# Title
# -----------------------------------
st.markdown(
    "<h1 style='text-align:center; color:white;'>✈️ Flight Ticket Price Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h4 style='text-align:center; color:white;'>Predict flight prices using Machine Learning</h4>",
    unsafe_allow_html=True
)

st.write("")

# -----------------------------------
# Input Form
# -----------------------------------
with st.form("prediction_form"):
    st.subheader("Enter Flight Details")

    airline = st.selectbox("Airline", ["IndiGo", "Air India", "SpiceJet", "Vistara", "Go First"])
    flight = st.text_input("Flight Code", "6E-203")
    source_city = st.selectbox("Source City", ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"])
    departure_time = st.text_input("Departure Time (HH:MM)", "22:30")
    stops = st.selectbox("Number of Stops", [0, 1, 2])
    arrival_time = st.text_input("Arrival Time (HH:MM)", "01:45")
    destination_city = st.selectbox("Destination City", ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"])
    travel_class = st.selectbox("Class", ["Economy", "Business"])
    duration = st.number_input("Duration (Minutes)", min_value=30, max_value=1000, value=195)
    days_left = st.number_input("Days Left for Departure", min_value=1, max_value=365, value=15)

    submit = st.form_submit_button("Predict Price")

# -----------------------------------
# Prediction Function
# -----------------------------------
def predict_price(input_data):
    df = pd.DataFrame([input_data])

    categorical_cols = [
        'airline', 'flight', 'source_city',
        'departure_time', 'arrival_time',
        'destination_city', 'class'
    ]

    df_encoded = pd.get_dummies(df, columns=categorical_cols)
    df_encoded = df_encoded.reindex(columns=training_columns, fill_value=0)

    prediction = model.predict(df_encoded)
    return round(prediction[0], 2)

# -----------------------------------
# Show Prediction
# -----------------------------------
if submit:
    input_data = {
        "airline": airline,
        "flight": flight,
        "source_city": source_city,
        "departure_time": departure_time,
        "stops": stops,
        "arrival_time": arrival_time,
        "destination_city": destination_city,
        "class": travel_class,
        "duration": duration,
        "days_left": days_left
    }

    price = predict_price(input_data)

    st.success(f" Predicted Flight Price: ₹ {price}")

# -----------------------------------
# Footer
# -----------------------------------
st.markdown(
    """
    <br><br>
    <h5 style='text-align:center; color:white;'>Developed by Devika✈️ </h5>
    """,
    unsafe_allow_html=True
)
