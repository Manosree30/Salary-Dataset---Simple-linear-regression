import streamlit as st
import pickle
import numpy as np

# Load the trained model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# App title
st.title("Salary Prediction App")

# Input: Years of Experience
years_exp = st.number_input("Enter Years of Experience:", min_value=0.0, step=0.1)

# Prediction button
if st.button("Predict Salary"):
    # Make prediction
    input_data = np.array([[years_exp]])
    predicted_salary = model.predict(input_data)[0]
    
    st.success(f"Predicted Salary: ₹{predicted_salary:,.2f}")
