import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the trained model
with open("MODEL (2).PKL", "rb") as f:
    model = pickle.load(f)

# Page configuration
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")

# Custom CSS for styling
st.markdown("""
<style>
body {
    background: linear-gradient(-45deg, #FFDEE9, #B5FFFC, #FFABAB, #FFC3A0);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}
@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
.stApp {
    font-family: 'Arial', sans-serif;
    color: #333;
}
input, select {
    border-radius: 10px;
    padding: 10px;
    margin: 5px 0;
    border: 2px solid #ff6b6b;
}
button {
    background-color: #ff6b6b;
    color: white;
    padding: 10px 20px;
    border-radius: 10px;
    border: none;
    cursor: pointer;
    transition: 0.3s;
}
button:hover {
    background-color: #ff8787;
}
.centered {
    max-width: 600px;
    margin: auto;
    padding: 20px;
    background: rgba(255, 255, 255, 0.85);
    border-radius: 20px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.2);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 style="text-align:center; color:#ff6b6b;">❤️ Heart Disease Prediction App ❤️</h1>', unsafe_allow_html=True)
st.markdown('<div class="centered">', unsafe_allow_html=True)

# --- User Inputs ---
st.subheader("Enter your health details:")

age = st.number_input("Age", min_value=1, max_value=120, value=30)
sex = st.selectbox("Sex", ["Male", "Female"])
trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
restecg = st.selectbox("Resting ECG results (0-2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

# Categorical variables for one-hot encoding
cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
slope = st.selectbox("Slope of the peak exercise ST segment", [0, 1, 2])
ca = st.selectbox("Number of major vessels (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia", [1, 2, 3])

# --- Map inputs to numeric ---
sex = 1 if sex == "Male" else 0
fbs = 1 if fbs == "Yes" else 0
exang = 1 if exang == "Yes" else 0

# --- One-hot encoding ---
cp_features = [1 if cp == i else 0 for i in range(4)]       # cp_0, cp_1, cp_2, cp_3
slope_features = [1 if slope == i else 0 for i in range(3)] # slope_0, slope_1, slope_2
thal_features = [1 if thal == i else 0 for i in range(1,4)] # thal_1, thal_2, thal_3

# Combine all features to match the model's 20 features
input_data = np.array([[age, sex, trestbps, chol, fbs, restecg, thalach, exang, oldpeak] + cp_features + slope_features + [ca] + thal_features])

# --- Prediction ---
if st.button("Predict Heart Disease"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ High Risk! Probability of Heart Disease: {probability:.2f}")
    else:
        st.success(f"✅ Low Risk! Probability of Heart Disease: {probability:.2f}")

st.markdown('</div>', unsafe_allow_html=True)
