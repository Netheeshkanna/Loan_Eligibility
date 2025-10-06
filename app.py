import streamlit as st
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("model/model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

st.title("🏦 Loan Eligibility Prediction")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
income = st.number_input("Applicant Income", min_value=0)
loan = st.number_input("Loan Amount", min_value=0)
credit = st.selectbox("Credit History", [1, 0])

if st.button("Predict"):
    gender_val = 1 if gender == "Male" else 0
    married_val = 1 if married == "Yes" else 0
    input_data = np.array([[gender_val, married_val, income, loan, credit]])
    input_scaled = scaler.transform(input_data)
    pred = model.predict(input_scaled)[0]
    
    if pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Denied")
