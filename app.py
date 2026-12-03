import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("student_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Score Prediction",
    page_icon="🎓"
)

# Application title
st.title("🎓 Student Score Prediction")

st.write("Predict your exam score using study hours.")

# User input
study_hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.5
)

# Prediction button
if st.button("Predict Score"):

    input_data = pd.DataFrame({
        "Study Hours": [study_hours]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Student Score: {prediction[0]:.2f}"
    )