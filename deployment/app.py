import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(
    page_title="Wellness Tourism Package Prediction",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Visit with Us - Tourism Package Prediction")
st.write("""
This application uses machine learning to predict whether a customer will purchase the newly introduced **Wellness Tourism Package**.
Input the customer and interaction details below to run the prediction model.
""")

# Load the pre-trained model
model_path = "model.pkl"
# If running in local deployment directory or via container:
if not os.path.exists(model_path):
    # Fallback paths
    model_path = os.path.join("..", "model_building", "model.pkl")

try:
    with open(model_path, 'rb') as model_file:
        model = pickle.load(model_file)
    st.success("✅ Predictive Model Loaded Successfully!")
except Exception as e:
    st.error(f"❌ Failed to load the predictive model: {e}")
    st.stop()

# Input Forms grouped by context
st.subheader("👤 Customer Profile")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    type_of_contact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])

with col2:
    num_person = st.number_input("Number of Persons Accompanying", min_value=1, max_value=10, value=2)
    pref_star = st.selectbox("Preferred Property Star Rating", [3, 4, 5])
    marital_status = st.selectbox("Marital Status", ["Unmarried", "Married", "Divorced"])
    num_trips = st.number_input("Average Annual Trips", min_value=1, max_value=20, value=3)
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=500000, value=25000)

st.subheader("📞 Sales Engagement Details")
col3, col4 = st.columns(2)

with col3:
    passport = st.selectbox("Holds Valid Passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
    children = st.number_input("Number of Children Accompanying (under age 5)", min_value=0, max_value=5, value=0)
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

with col4:
    pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    followups = st.slider("Number of Followups", 1, 10, 3)
    duration_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=120, value=15)

# Format the user input into a single sample DataFrame matching dataset columns
input_data = pd.DataFrame({
    'Age': [age],
    'TypeofContact': [type_of_contact],
    'CityTier': [city_tier],
    'Occupation': [occupation],
    'Gender': [gender],
    'NumberOfPersonVisiting': [num_person],
    'PreferredPropertyStar': [pref_star],
    'MaritalStatus': [marital_status],
    'NumberOfTrips': [num_trips],
    'Passport': [1 if passport == "Yes" else 0],
    'OwnCar': [1 if own_car == "Yes" else 0],
    'NumberOfChildrenVisiting': [children],
    'Designation': [designation],
    'MonthlyIncome': [monthly_income],
    'PitchSatisfactionScore': [pitch_satisfaction],
    'ProductPitched': [product_pitched],
    'NumberOfFollowups': [followups],
    'DurationOfPitch': [duration_pitch]
})

st.markdown("***")
if st.button("🔮 Predict Wellness Package Purchase Decision", type="primary"):
    try:
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0][1]
        
        st.subheader("📊 Prediction Output")
        if prediction == 1:
            st.balloons()
            st.success(f"🚀 **High Purchase Probability!** The model predicts the customer is **LIKELY** to purchase the Wellness Tourism Package (Confidence: {prediction_proba:.1%}).")
        else:
            st.info(f"⚠️ **Low Purchase Probability.** The model predicts the customer is **UNLIKELY** to purchase the Wellness Tourism Package (Confidence of purchase: {prediction_proba:.1%}).")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
