from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_REPO = "rahulkarna/tourism-package-model"
APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="✈️", layout="wide")

@st.cache_resource
def load_model():
    model_file = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="best_tourism_model.joblib"
    )
    return joblib.load(model_file)

@st.cache_data
def load_choices():
    with open(APP_DIR / "choices.json", encoding="utf-8") as f:
        return json.load(f)

try:
    model = load_model()
    choices = load_choices()
except Exception as exc:
    st.error("The application could not load its model or category choices.")
    st.caption("Check that the Hugging Face model repository is public and that choices.json is present beside app.py.")
    st.exception(exc)
    st.stop()

st.title("✈️ Visit with Us: Wellness Package Prediction")
st.write("Enter the customer and pitch details to estimate the likelihood of purchasing the Wellness Tourism Package.")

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

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city_tier, "Occupation": occupation,
        "Gender": gender, "NumberOfPersonVisiting": persons, "PreferredPropertyStar": star,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": int(passport == "Yes"),
        "OwnCar": int(own_car == "Yes"), "NumberOfChildrenVisiting": children,
        "Designation": designation, "MonthlyIncome": income, "PitchSatisfactionScore": satisfaction,
        "ProductPitched": product, "NumberOfFollowups": followups, "DurationOfPitch": duration,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Purchase probability", f"{probability:.1%}")
    if probability >= 0.5:
        st.success("Likely to purchase the Wellness Tourism Package.")
    else:
        st.warning("Unlikely to purchase the Wellness Tourism Package.")
