import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("best_model.pkl")

st.set_page_config(page_title="Insurance Charge Predictor", page_icon="💰", layout="centered")

st.title("💰 Insurance Charge Predictor")
st.write("Estimate medical insurance charges based on personal details.")

st.sidebar.header("Enter your details")

age = st.sidebar.slider("Age", min_value=18, max_value=64, value=30)
sex = st.sidebar.radio("Sex", ["male", "female"])
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
children = st.sidebar.slider("Number of children", min_value=0, max_value=5, value=0)
smoker = st.sidebar.radio("Smoker", ["no", "yes"])
region = st.sidebar.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

if st.sidebar.button("Predict Charges"):
    # Encode inputs exactly the same way as during training
    sex_encoded = 0 if sex == "male" else 1
    smoker_encoded = 0 if smoker == "no" else 1

    input_df = pd.DataFrame({
        "age": [age],
        "sex": [sex_encoded],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker_encoded],
        "region_northwest": [1 if region == "northwest" else 0],
        "region_southeast": [1 if region == "southeast" else 0],
        "region_southwest": [1 if region == "southwest" else 0],
    })

    prediction = model.predict(input_df)[0]

    st.subheader("Predicted Insurance Charge")
    st.metric(label="Estimated annual charge", value=f"${prediction:,.2f}")

    avg_charge = 13270.42  # dataset average from your EDA
    if prediction > avg_charge:
        st.write(f"This is **above** the dataset average of ${avg_charge:,.2f}.")
    else:
        st.write(f"This is **below** the dataset average of ${avg_charge:,.2f}.")

    if smoker == "yes":
        st.warning("Smoking status significantly increases predicted charges, consistent with the dataset's strongest predictor.")