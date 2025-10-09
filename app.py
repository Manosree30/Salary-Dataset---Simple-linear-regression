import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("Salary Prediction Based on Years of Experience")

# Input for years of experience
years_experience = st.number_input("Enter Years of Experience", min_value=0.0, max_value=30.0, step=0.1)

if st.button("Predict Salary"):
    # Prepare input for prediction
    input_data = pd.DataFrame({'YearsExperience': [years_experience]})
    predicted_salary = model.predict(input_data)
