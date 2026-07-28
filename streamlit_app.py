import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = joblib.load("best_model.pkl")

st.title("Insurance Charge Predictor")
st.write("Enter your details below to estimate insurance charges.")

age = st.number_input("Age", min_value=18, max_value=64, value=30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
children = st.number_input("Number of children", min_value=0, max_value=5, value=0)
smoker = st.selectbox("Smoker", ["no", "yes"])
region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Predict"):
    input_df = pd.DataFrame({
        "age": [age],
        "bmi": [bmi],
        "children": [children],
        "sex_male": [1 if sex == "male" else 0],
        "smoker_yes": [1 if smoker == "yes" else 0],
        "region_northwest": [1 if region == "northwest" else 0],
        "region_southeast": [1 if region == "southeast" else 0],
        "region_southwest": [1 if region == "southwest" else 0],
    })

    prediction = model.predict(input_df)[0]
    st.write(f"Predicted insurance charge: ${prediction:,.2f}")