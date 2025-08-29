import streamlit as st
import pandas as pd
import joblib

# ==============================
# Load Model
# ==============================
MODEL_PATH = "best_restaurant_revenue_model.pkl"
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Restaurant Revenue Prediction",
                   layout="centered",
                   page_icon="🍽️")

# ==============================
# App Title & Description
# ==============================
st.title("🍽️ Restaurant Revenue Prediction")
st.markdown("""
This application predicts **restaurant revenue** based on your provided details.  
Enter the information below and get an instant prediction.  
The model is trained using advanced machine learning techniques (Linear Regression, Random Forest, XGBoost).
""")

# ==============================
# Sidebar - Info
# ==============================
st.sidebar.header("ℹ️ About the Project")
st.sidebar.markdown("""
- **Goal:** Help restaurant owners/managers predict revenue using data-driven insights.  
- **Algorithms Used:** Linear Regression, Random Forest, XGBoost  
- **Dataset:** Historical restaurant data from Kaggle  
- **Framework:** Streamlit + Scikit-learn + XGBoost  
""")

# ==============================
# User Inputs
# ==============================
st.subheader("Enter Restaurant Details")

# Example inputs - adjust according to your dataset columns
city = st.selectbox("City", ["New York", "Los Angeles", "Chicago", "Other"])
restaurant_type = st.selectbox("Restaurant Type", ["Casual Dining", "Fine Dining", "Cafe", "Fast Food", "Other"])
parking = st.selectbox("Parking Availability", ["Yes", "No"])
open_year = st.number_input("Opening Year", min_value=1980, max_value=2025, value=2015)
promotion_active = st.selectbox("Promotion Active", ["Yes", "No"])
staff_count = st.number_input("Number of Staff", min_value=1, value=10)
avg_monthly_customers = st.number_input("Average Monthly Customers", min_value=0, value=500)

# ==============================
# Feature Engineering
# ==============================
restaurant_age = 2025 - open_year
is_metro = 1 if city in ["New York", "Los Angeles", "Chicago"] else 0

# Prepare input DataFrame
input_data = pd.DataFrame({
    "City": [city],
    "Type": [restaurant_type],
    "Parking Availability": [1 if parking == "Yes" else 0],
    "Promotion Active": [1 if promotion_active == "Yes" else 0],
    "Staff Count": [staff_count],
    "Avg Monthly Customers": [avg_monthly_customers],
    "Restaurant_Age": [restaurant_age],
    "Is_Metro": [is_metro]
})

# ==============================
# Prediction
# ==============================
if st.button("🔮 Predict Revenue"):
    prediction = model.predict(input_data)[0]
    st.success(f"💰 Estimated Annual Revenue: **${prediction:,.2f}**")
    st.markdown("""
    **Note:** Predictions are based on historical patterns.  
    For best accuracy, ensure your inputs reflect actual operational details.
    """)

# ==============================
# Footer
# ==============================
st.markdown("---")
st.markdown("Developed with ❤️ using [Streamlit](https://streamlit.io/) & Machine Learning")



