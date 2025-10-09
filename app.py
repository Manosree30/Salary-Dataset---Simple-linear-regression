# app.py
import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Load the trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Page configuration
st.set_page_config(page_title="Salary Prediction App", page_icon="💰", layout="centered")

# Header
st.markdown("<h1 style='text-align: center; color: darkblue;'>💰 Salary Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Predict your salary based on years of experience</p>", unsafe_allow_html=True)
st.write("---")

# Sidebar for input
st.sidebar.header("Input Parameters")
years_exp = st.sidebar.slider("Years of Experience:", 0, 50, 5, help="Select your years of experience")

# Predict button
if st.sidebar.button("Predict Salary"):
    # Prediction
    prediction = model.predict(pd.DataFrame({"YearsExperience": [years_exp]}))
    
    # Display result in a card-like format
    st.success(f"💵 Predicted Salary: ${prediction[0]:,.2f}")
    
    # Optional: show a trend chart
    st.subheader("Salary Trend for Your Experience")
    years = np.arange(0, 51, 1)
    salaries = model.predict(pd.DataFrame({"YearsExperience": years}))
    salary_df = pd.DataFrame({"YearsExperience": years, "Salary": salaries})
    
    st.line_chart(salary_df.set_index("YearsExperience"))

# Footer
st.write("---")
st.markdown("<p style='text-align: center; color: gray;'>Developed with ❤️ using Streamlit</p>", unsafe_allow_html=True)
