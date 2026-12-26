import os
import joblib
import streamlit as st
import pandas as pd

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
# Colours and font are set in .streamlit/config.toml
st.set_page_config(
    page_title="HeartGuard AI | Heart Disease Risk",
    page_icon=":material/cardiology:",
    layout="wide",
)

st.html("""
<style>
    .stMainBlockContainer { max-width: 1240px; padding-top: 4.5rem; padding-bottom: 3rem; }
    .stForm, .st-key-result { background: #FFFFFF; padding: 1.5rem; }
    .stForm h3, .st-key-result h3 { font-size: 1.25rem; padding: .25rem 0; }
    .hg-header { border-bottom: 1px solid #CBD8DF; padding-bottom: 1.25rem; }
    .hg-brand { color: #0E7490; font-weight: 700; margin: 0 0 .5rem; }
    .hg-header h1 { font-size: 2.25rem; line-height: 1.2; margin: 0 0 .5rem; padding: 0; }
    .hg-header p.hg-intro { color: #475569; max-width: 65ch; margin: 0; line-height: 1.5; }
    .hg-level { font-size: 1.125rem; font-weight: 700; margin: 0; }
    .hg-value { font-size: 3.5rem; font-weight: 700; line-height: 1.1; margin: .25rem 0; }
    .hg-label { color: #475569; margin: 0 0 1rem; }
    .hg-track { position: relative; height: 12px; border-radius: 6px; background: #E2EAEE; }
    .hg-fill { height: 100%; border-radius: 6px; }
    .hg-mark { position: absolute; left: 50%; top: -4px; height: 20px; width: 2px; background: #12303D; }
    .hg-scale { display: flex; justify-content: space-between; color: #475569; font-size: .875rem; margin-top: .5rem; }
    .hg-high { color: #B42318; } .hg-low { color: #047857; }
    .hg-high-bg { background: #B42318; } .hg-low-bg { background: #047857; }
</style>
""")

# ==========================================
# 2. LOAD MODEL (Cached for Performance)
# ==========================================
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, '..', 'models', 'heart_disease_pipeline.pkl')
    
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        return None

pipeline = load_model()

# ==========================================
# 3. HEADER
# ==========================================
st.html("""
<div class="hg-header">
    <p class="hg-brand">HeartGuard AI</p>
    <h1>Heart disease risk assessment</h1>
    <p class="hg-intro">Enter 13 clinical measurements to estimate the likelihood of heart disease.
    For screening purposes only. This tool does not replace a doctor's diagnosis.</p>
</div>
""")

if pipeline is None:
    st.error("Model file not found. Please ensure `models/heart_disease_pipeline.pkl` exists.")
    st.stop()

form_col, result_col = st.columns([2, 1], gap="medium")

# ==========================================
# 4. INPUT FORM
# ==========================================
# Option values must use the same codes as data/heart_disease.csv:
# cp 1-4, slope 1-3, thal 3/6/7
with form_col, st.form("prediction_form"):
    st.subheader("Patient and vitals")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=50)
        trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 200, 120)
    with c2:
        sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

    st.subheader("Clinical history")
    c3, c4 = st.columns(2)
    with c3:
        cp = st.selectbox(
            "Chest pain type", options=[1, 2, 3, 4],
            format_func=lambda x: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x - 1]
        )
        restecg = st.selectbox(
            "Resting ECG", options=[0, 1, 2],
            format_func=lambda x: ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"][x]
        )
    with c4:
        fbs = st.selectbox("Fasting blood sugar above 120 mg/dl", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

    st.subheader("Stress test and imaging")
    c5, c6 = st.columns(2)
    with c5:
        thalach = st.number_input("Maximum heart rate (bpm)", 60, 220, 150)
        oldpeak = st.number_input("ST depression", 0.0, 10.0, 1.0, step=0.1, format="%.1f", help="ST depression induced by exercise, relative to rest")
        ca = st.selectbox("Major vessels (0-3)", options=[0, 1, 2, 3], help="Number of major vessels colored by fluoroscopy")
    with c6:
        exang = st.selectbox("Exercise-induced angina", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
        slope = st.selectbox("ST slope", options=[1, 2, 3], format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x - 1], help="Slope of the ST segment at peak exercise")
        thal = st.selectbox("Thalassemia", options=[3, 6, 7], format_func=lambda x: {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}[x])

    submit_button = st.form_submit_button("Assess risk", type="primary", width="stretch")

# ==========================================
# 5. PREDICTION AND RESULT
# ==========================================
with result_col:
    with st.container(border=True, key="result"):
        st.subheader("Result")

        if not submit_button:
            st.write("Complete the form and select **Assess risk** to see the estimate here.")
        else:
            # Dictionary must match the exact column names the model was trained on
            input_df = pd.DataFrame([{
                'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
                'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
                'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
            }])

            try:
                prediction = pipeline.predict(input_df)[0]
                proba = pipeline.predict_proba(input_df)[0][1]
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")
            else:
                level = "high" if prediction == 1 else "low"
                st.html(f"""
                <div role="status">
                    <p class="hg-level hg-{level}">{level.capitalize()} risk</p>
                    <p class="hg-value">{proba:.1%}</p>
                    <p class="hg-label">Estimated probability of heart disease</p>
                </div>
                <div aria-hidden="true">
                    <div class="hg-track">
                        <div class="hg-fill hg-{level}-bg" style="width: {proba:.1%}"></div>
                        <div class="hg-mark"></div>
                    </div>
                    <div class="hg-scale"><span>0%</span><span>50% threshold</span><span>100%</span></div>
                </div>
                """)
                st.markdown("**Recommendation**")
                if prediction == 1:
                    st.write("The patient shows signs indicative of heart disease. Please refer to a cardiologist promptly.")
                else:
                    st.write("Maintain a healthy lifestyle. Regular annual checkups are advised.")

    with st.expander("About this model"):
        st.markdown("""
- **Model:** Random Forest classifier
- **Accuracy:** about 85% on test data
- **Data:** UCI Heart Disease dataset, 303 patients
- **Author:** RadyAi Data
""")
