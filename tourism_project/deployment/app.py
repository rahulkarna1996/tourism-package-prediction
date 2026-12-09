import json
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_REPO = "rahulkarna/tourism-package-model"

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="✈️")

@st.cache_resource
def load_model():
    return joblib.load(hf_hub_download(MODEL_REPO, "best_tourism_model.joblib"))

model = load_model()
with open("choices.json") as f:
    choices = json.load(f)

st.title("✈️ Visit with Us: Wellness Package Prediction")
st.write("Enter the customer and pitch details to predict whether the customer will buy the Wellness Tourism Package.")

c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    contact = st.selectbox("Type of Contact", choices["TypeofContact"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", choices["Occupation"])
    gender = st.selectbox("Gender", choices["Gender"])
    persons = st.number_input("Number of Persons Visiting", 1, 10, 2)
    star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
    marital = st.selectbox("Marital Status", choices["MaritalStatus"])
    trips = st.number_input("Number of Trips per Year", 0, 30, 3)
with c2:
    passport = st.selectbox("Has Passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
    children = st.number_input("Children Visiting (under 5)", 0, 5, 0)
    designation = st.selectbox("Designation", choices["Designation"])
    income = st.number_input("Monthly Income", 0, 1000000, 25000, step=500)
    satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product = st.selectbox("Product Pitched", choices["ProductPitched"])
    followups = st.number_input("Number of Follow-ups", 0, 10, 3)
    duration = st.number_input("Duration of Pitch (minutes)", 0, 120, 15)

if st.button("Predict"):
    row = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city_tier, "Occupation": occupation,
        "Gender": gender, "NumberOfPersonVisiting": persons, "PreferredPropertyStar": star,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": int(passport == "Yes"),
        "OwnCar": int(own_car == "Yes"), "NumberOfChildrenVisiting": children,
        "Designation": designation, "MonthlyIncome": income, "PitchSatisfactionScore": satisfaction,
        "ProductPitched": product, "NumberOfFollowups": followups, "DurationOfPitch": duration,
    }])
    prob = float(model.predict_proba(row)[0, 1])
    if prob >= 0.5:
        st.success(f"Likely to purchase the Wellness Package (probability {prob:.1%})")
    else:
        st.warning(f"Unlikely to purchase the Wellness Package (probability {prob:.1%})")
