import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# App title
st.title("💰 Salary Prediction App")
st.write("Predict salary based on years of experience.")

# User input
years_exp = st.number_input("Enter Years of Experience:", min_value=0.0, max_value=50.0, step=0.1)

# Predict button
if st.button("Predict Salary"):
    prediction = model.predict(pd.DataFrame({"YearsExperience": [years_exp]}))
    st.success(f"Predicted Salary: ${prediction[0]:,.2f}")
