import streamlit as st
import numpy as np
import pickle
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from tensorflow.keras.models import load_model

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ANN | Diabetes Prediction",
    layout="centered"
)

# ── Load CSS ─────────────────────────────────────────────────────────────────
with open("static/css/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Load Model & Artifacts ───────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = load_model("models/ann_model.keras")
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
<<<<<<< HEAD
    with open("models/meta.pkl", "rb") as f:
        meta = pickle.load(f)
    return model, scaler, feature_names, meta

model, scaler, feature_names, meta = load_artifacts()

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="header-block">', unsafe_allow_html=True)
st.markdown("##  ANN Classification")
st.markdown("##### Diabetes Prediction — Pima Indians Dataset")
=======
    return model, scaler, feature_names

model, scaler, feature_names = load_artifacts()

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="header-block">', unsafe_allow_html=True)
st.markdown("## ANN Classification")
st.markdown("##### Diabetes Prediction — Pima Indians Dataset")
st.info("This dataset is based on female patients (Pima Indian women, age ≥ 21)")
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ── Model Info Cards ─────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="info-card"><p class="card-label">Algorithm</p><p class="card-value">ANN</p></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="info-card"><p class="card-label">Task</p><p class="card-value">Binary Classification</p></div>', unsafe_allow_html=True)
with col3:
<<<<<<< HEAD
    st.markdown(f'<div class="info-card"><p class="card-label">Test Accuracy</p><p class="card-value">{meta["test_accuracy"]*100:.2f}%</p></div>', unsafe_allow_html=True)
=======
    st.markdown('<div class="info-card"><p class="card-label">Test Accuracy</p><p class="card-value">~73%</p></div>', unsafe_allow_html=True)
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017

st.markdown("---")

# ── Input Form ───────────────────────────────────────────────────────────────
st.markdown("###  Enter Patient Data")

c1, c2 = st.columns(2)
with c1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
    glucose     = st.number_input("Glucose (mg/dL)", min_value=0, max_value=300, value=120)
    bp          = st.number_input("Blood Pressure (mmHg)", min_value=0, max_value=150, value=70)
    skin        = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20)
with c2:
    insulin     = st.number_input("Insulin (μU/mL)", min_value=0, max_value=900, value=80)
    bmi         = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    dpf         = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age         = st.number_input("Age", min_value=1, max_value=120, value=30)

st.markdown("---")

# ── Predict ──────────────────────────────────────────────────────────────────
<<<<<<< HEAD
if st.button("🔍  Predict", use_container_width=True):
=======
if st.button("  Predict", use_container_width=True):
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)
    prob = float(model.predict(input_scaled, verbose=0)[0][0])
    label = 1 if prob >= 0.5 else 0
    confidence = prob if label == 1 else 1 - prob

    st.markdown("###  Prediction Result")

    if label == 1:
        st.markdown(
            f'<div class="result-box danger">'
<<<<<<< HEAD
=======
            f'<span class="result-icon">⚠️</span>'
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
            f'<span class="result-text">Diabetic</span>'
            f'<span class="result-conf">Confidence: {confidence*100:.1f}%</span>'
            f'</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-box safe">'
<<<<<<< HEAD
=======
            f'<span class="result-icon">✅</span>'
>>>>>>> 0381d57d41acffb180edfdcbee7d06f86eea2017
            f'<span class="result-text">Not Diabetic</span>'
            f'<span class="result-conf">Confidence: {confidence*100:.1f}%</span>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown(f"**Raw Probability:** `{prob:.4f}`")

