import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the model
with open("kidney_model.pkl", "rb") as f:
    data = pickle.load(f)

# --- PAGE SETUP ---
st.set_page_config(page_title="RenalSense AI Dashboard", layout="wide")

# Custom CSS for a professional look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .result-card { padding: 30px; border-radius: 15px; color: white; text-align: center; margin-bottom: 20px; }
    .metric-label { font-size: 1.2rem; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

st.title("🏥 RenalSense: Advanced Kidney Health Dashboard")
st.write("Machine Learning Decision Support System for Chronic Kidney Disease")
st.write("---")

# --- SIDEBAR INPUTS ---
with st.sidebar:
    st.header("📋 Patient Records")
    algo_name = st.selectbox("Select Intelligence Model", list(data['models'].keys()))
    
    st.subheader("Vitals Input")
    age = st.slider("Age", 1, 100, 45)
    bp = st.number_input("Blood Pressure (Diastolic)", 50, 180, 70)
    hemo = st.slider("Hemoglobin Level", 3.0, 18.0, 15.0)
    
    st.subheader("Lab Results")
    sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025], index=4)
    al = st.select_slider("Albumin (Protein)", options=[0, 1, 2, 3, 4, 5], value=0)

# --- CALCULATION ---
model = data['models'][algo_name]
# Input order must match: age, bp, sg, al, hemo
user_input = np.array([[age, bp, sg, al, hemo]])
prediction = model.predict(user_input)[0]
probability = model.predict_proba(user_input)[0]

# --- MAIN DASHBOARD ---
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("🔍 Diagnostic Result")
    
    if prediction == 1:
        # RED CARD FOR RISK
        st.markdown(f"""
            <div class="result-card" style="background-color: #d9534f; border: 4px solid #c9302c;">
                <h1 style="margin:0;">⚠️ AT RISK</h1>
                <p style="font-size: 1.5rem;">CKD Indicators Detected</p>
                <hr>
                <h2>Confidence: {probability[1]*100:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        st.error("**Clinical Note:** High Albumin or Low Hemoglobin detected. Immediate specialist referral recommended.")
    else:
        # GREEN CARD FOR HEALTHY
        st.markdown(f"""
            <div class="result-card" style="background-color: #5cb85c; border: 4px solid #4cae4c;">
                <h1 style="margin:0;">✅ HEALTHY</h1>
                <p style="font-size: 1.5rem;">No CKD Indicators Found</p>
                <hr>
                <h2>Confidence: {probability[0]*100:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        st.success("**Clinical Note:** Biomarkers are within normal physiological ranges.")

    # Model Info Card
    with st.expander("Technical Model Details"):
        st.write(f"**Current Algorithm:** {algo_name}")
        st.write("This model was trained on the UCI Kidney Disease Dataset using 5-fold cross-validation.")

with col2:
    st.subheader("📊 Patient Profile Analysis")
    st.write("Comparison of patient values against healthy averages:")

    # GRAPHING
    # We normalize values so they can all fit on one chart (0 to 1 scale)
    labels = ['Blood Pressure', 'Specific Gravity', 'Albumin (Lower is Better)', 'Hemoglobin']
    # Normal ranges (Simplified for visualization)
    healthy_vals = [70/180, 1.025/1.025, 0/5, 15/18]
    patient_vals = [bp/180, sg/1.025, al/5, hemo/18]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width/2, healthy_vals, width, label='Normal Range', color='#BDC3C7')
    ax.bar(x + width/2, patient_vals, width, label='Patient Value', color='#3498DB')

    ax.set_ylabel('Normalized Scale')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.legend()
    
    st.pyplot