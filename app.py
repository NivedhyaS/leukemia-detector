# app.py
import streamlit as st
import joblib
import numpy as np

# Load model and preprocessing tools
model = joblib.load("public_leukemia_model.pkl")
scaler = joblib.load("public_scaler.pkl")
encoder = joblib.load("public_encoder.pkl")

st.set_page_config(page_title="Leukemia Detection App", layout="centered")

st.title("🩸 Leukemia Detection System")
st.write("Enter your blood test values below to predict health status.")

# Input fields
wbc = st.number_input("White Blood Cell Count", min_value=1000.0, max_value=20000.0, step=100.0)
rbc = st.number_input("Red Blood Cell Count", min_value=2.0, max_value=7.0, step=0.1)
hemo = st.number_input("Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, step=0.1)
platelets = st.number_input("Platelet Count", min_value=20000.0, max_value=600000.0, step=1000.0)
lymph = st.number_input("Lymphocyte %", min_value=0.0, max_value=100.0, step=0.5)
mono = st.number_input("Monocyte %", min_value=0.0, max_value=100.0, step=0.5)

# Predict button
if st.button("Predict"):
    input_data = np.array([[wbc, rbc, hemo, platelets, lymph, mono]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    result = encoder.inverse_transform(prediction)[0]

    if result == "Healthy":
        st.success("✅ You appear Healthy! No signs of leukemia detected.")
    else:
        st.error("⚠️ Warning: You are at risk of leukemia. Please consult a doctor immediately.")
