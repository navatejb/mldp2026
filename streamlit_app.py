import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Insurance Charge Predictor", layout="centered")

model = joblib.load("best_model.pkl")

st.markdown("""
    <style>
    .stApp {
        background-color: #f0f4f8;
    }
    h1 {
        color: #1a5276;
    }
    h3 {
        color: #1a5276;
    }
    .stButton>button {
        background-color: #1a5276;
        color: white;
        border-radius: 8px;
        height: 3em;
        width: 100%;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #154360;
        color: white;
    }
    div[data-testid="stMetricValue"] {
        color: #1a5276;
    }
    div[data-testid="stNumberInput"] input {
        border: 2px solid #1a5276;
        border-radius: 6px;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        border: 2px solid #1a5276;
        border-radius: 6px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Insurance Charge Predictor")
st.write("Enter your details below to estimate your medical insurance charges.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=64, value=30)
    height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0)
    children = st.number_input("Number of children", min_value=0, max_value=5, value=0)

with col2:
    sex = st.selectbox("Sex", ["male", "female"])
    weight = st.number_input("Weight (kg)", min_value=20.0, max_value=200.0, value=70.0)
    smoker = st.selectbox("Smoker", ["no", "yes"])

region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

st.divider()

if st.button("Predict Charges", use_container_width=True):
    bmi = weight / ((height / 100) ** 2)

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

    st.subheader("Result")
    st.metric(label="Calculated BMI", value=f"{bmi:.1f}")
    st.metric(label="Predicted Insurance Charge", value=f"${prediction:,.2f}")