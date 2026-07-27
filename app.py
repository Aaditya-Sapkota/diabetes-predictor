import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")

# ---------- Load model, scaler, and column order (cached so it loads once) ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("logistic_regression_model.joblib")
    scaler = joblib.load("diabees_scaler.joblib")
    columns = joblib.load("feature_columns.joblib")
    return model, scaler, columns

model, scaler, FEATURE_COLUMNS = load_artifacts()

label_map = {
    0: "There is no chance of having diabetes",
    1: "There is chance of having diabetes",
}

st.title("🩺 Diabetes Risk Predictor")
st.write(
    "Fill in your health details below and click **Predict** to see the model's result. "
    "This uses a logistic regression model trained on the class diabetes dataset."
)

st.divider()

# ---------- Input form ----------
with st.form("patient_form"):
    st.subheader("Your details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=24)
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.6, step=0.1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=250.0, value=100.0, step=0.1)
        blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=40.0, max_value=180.0, value=80.0, step=0.1)
        hba1c = st.number_input("HbA1c (%)", min_value=3.0, max_value=15.0, value=5.0, step=0.1)
        triglycerides = st.number_input("Triglycerides (mg/dL)", min_value=30.0, max_value=500.0, value=150.0, step=0.1)
        ldl = st.number_input("LDL (mg/dL)", min_value=-20.0, max_value=250.0, value=100.0, step=0.1)

    with col2:
        hdl = st.number_input("HDL (mg/dL)", min_value=-20.0, max_value=150.0, value=50.0, step=0.1)
        waist = st.number_input("Waist Circumference (cm)", min_value=30.0, max_value=200.0, value=90.0, step=0.1)
        hip = st.number_input("Hip Circumference (cm)", min_value=30.0, max_value=200.0, value=100.0, step=0.1)
        whr = st.number_input("Waist-to-Hip Ratio (WHR)", min_value=0.3, max_value=2.0, value=0.9, step=0.01)
        family_history = st.selectbox("Family History of Diabetes", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        diet_type = st.selectbox("Diet Type", options=[0, 1, 2], help="Category used in the training dataset (0, 1, or 2)")
        hypertension = st.selectbox("Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        medication_use = st.selectbox("Currently on Medication", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    submitted = st.form_submit_button("Predict", use_container_width=True)

# ---------- Prediction ----------
if submitted:
    # Build the row in the EXACT column order the model was trained on
    input_dict = {
        "Age": age,
        "Pregnancies": pregnancies,
        "BMI": bmi,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "HbA1c": hba1c,
        "LDL": ldl,
        "HDL": hdl,
        "Triglycerides": triglycerides,
        "WaistCircumference": waist,
        "HipCircumference": hip,
        "WHR": whr,
        "FamilyHistory": family_history,
        "DietType": diet_type,
        "Hypertension": hypertension,
        "MedicationUse": medication_use,
    }

    patient_sample = pd.DataFrame([[input_dict[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

    patient_sample_scaled = scaler.transform(patient_sample)
    prediction = model.predict(patient_sample_scaled)[0]
    probability = model.predict_proba(patient_sample_scaled)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ {label_map[1]}")
    else:
        st.success(f"✅ {label_map[0]}")

    st.metric("Estimated probability of diabetes", f"{probability * 100:.1f}%")
    st.caption("This is a student project for learning purposes only — not medical advice.")
