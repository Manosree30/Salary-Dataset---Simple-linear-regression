import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="Salary Prediction App", page_icon="💰", layout="centered")

st.title("💼 Salary Prediction App")
st.markdown("### Predict Employee Salary Based on Years of Experience")
st.info("Enter fractional years (e.g., 2.5, 7.8) to get precise predictions.")

# Load model
try:
    with open("Salary-Dataset-linear-regression/model.pkl", "rb") as file:
        model = pickle.load(file)
except Exception as e:
    st.error(f"⚠️ Error loading model: {e}")
    st.stop()

# Input
years = st.number_input(
    "Enter Years of Experience:",
    min_value=0.0,
    max_value=50.0,
    value=2.5,
    step=0.1,
    format="%.1f"
)

# Prediction
if st.button("Predict Salary 💰"):
    input_data = np.array([[years]])
    prediction = model.predict(input_data)
    salary = round(prediction[0], 2)
    st.success(f"Predicted Salary for {years:.1f} years: ₹{salary:,.2f}")

# Optional visualization
years_arr = np.arange(0, 50.1, 0.5)
salaries = model.predict(years_arr.reshape(-1, 1))
df_plot = pd.DataFrame({"YearsExperience": years_arr, "PredictedSalary": salaries})
st.line_chart(df_plot.set_index("YearsExperience"))

st.markdown("---")
st.markdown("👩‍💻 *Developed by Manosree Nagarajan*")
