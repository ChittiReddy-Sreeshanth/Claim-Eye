import sys
import os
import hashlib
import numpy as np
from PIL import Image
import streamlit as st
import importlib

# -----------------------------
# Path setup
# -----------------------------
try:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
except NameError:
    sys.path.append(os.path.abspath('..'))

# -----------------------------
# Import utils
# -----------------------------
from utils.preprocessing import preprocess_image, extract_metadata
from utils.explainability import generate_heatmap_overlay
from utils.aggregator import (
    calculate_claim_confidence,
    generate_final_report,
    generate_reasoning_text
)

# -----------------------------
# Streamlit Config
# -----------------------------
st.set_page_config(
    page_title="ClaimEye – AI Damage & Fraud Assessor",
    layout="wide",
    page_icon="🚗"
)

# -----------------------------
# Theme Toggle
# -----------------------------
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "dark"

theme = st.session_state["theme_mode"]
toggle_label = "☀️ Light Mode" if theme == "dark" else "🌙 Dark Mode"
if st.button(toggle_label, use_container_width=False):
    st.session_state["theme_mode"] = "light" if theme == "dark" else "dark"
    st.rerun()

# -----------------------------
# Styling
# -----------------------------
if st.session_state["theme_mode"] == "dark":
    bg_gradient = "linear-gradient(180deg, #0a0f14 0%, #161b22 100%)"
    text_color = "#e6e6e6"
    accent = "#00b4d8"
    secondary = "#0077b6"
else:
    bg_gradient = "linear-gradient(180deg, #ffffff 0%, #e6f7ff 100%)"
    text_color = "#0d1117"
    accent = "#0077b6"
    secondary = "#00b4d8"

st.markdown(f"""
<style>
body, [class*="block-container"] {{
    background: {bg_gradient};
    color: {text_color};
    font-family: 'Inter', sans-serif;
}}
h1, h2, h3, h4 {{
    color: {accent};
}}
hr {{
    border: none;
    height: 1px;
    background: linear-gradient(to right, {accent}, {secondary});
    margin: 25px 0;
}}
@keyframes grow {{
  from {{ width: 0%; }}
  to {{ width: var(--width)%; }}
}}
.conf-bar {{
    height: 14px;
    border-radius: 8px;
    overflow: hidden;
    background: rgba(80,80,80,0.4);
    margin-top: 4px;
}}
.conf-fill {{
    height: 100%;
    width: var(--width)%;
    background: var(--color);
    animation: grow 1.3s ease-out forwards;
}}
.summary-box {{
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 20px;
    margin-top: 10px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.2);
}}
.footer {{
    text-align:center;
    font-size:13px;
    color:{'#999' if theme=='dark' else '#333'};
    margin-top:30px;
}}
.center-button {{
    display: flex;
    justify-content: center;
    margin-top: 25px;
}}
button.analyze-btn {{
    background-color: {accent} !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 10px 25px !important;
    border: none !important;
}}
.authentic-text {{
    color: #06d6a0;
    font-weight: 700;
}}
.tampered-text {{
    color: #ef476f;
    font-weight: 700;
}}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Fraud Risk Visual
# -----------------------------
def fraud_risk_visual(fraud_label, fraud_conf):
    colors = {"Low": "#06d6a0", "Medium": "#ffd166", "High": "#ef476f"}
    color = colors.get(fraud_label, "#999")
    pct = int(fraud_conf * 100)
    html = f"""
    <div style="
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 12px 18px;
        margin-top: 10px;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 3px 10px rgba(0,0,0,0.2);
    ">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="font-weight:600;">Fraud Risk:</span>
            <span style="color:{color}; font-weight:700;">{fraud_label} ({pct}%)</span>
        </div>
        <div class="conf-bar" style="--width:{pct}; --color:{color}">
            <div class="conf-fill" style="--width:{pct}; --color:{color}"></div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
st.title("ClaimEye – AI Damage & Fraud Assessor")
st.caption("Built for CHUBB Hackathon 2025 | Smart Damage Detection • Fraud Insight • Explainable AI")
st.markdown("---")

# -----------------------------
# Cache Models Once
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    inference = importlib.import_module("models.inference")
    tamper_inference = importlib.import_module("models.tamper_inference")
    fraud_model = importlib.import_module("models.fraud_model")
    return inference.run_model_pipeline, tamper_inference.run_tamper_model, fraud_model.run_fraud_model

with st.spinner("Loading AI models..."):
    run_model_pipeline, run_tamper_model, run_fraud_model = load_models()

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader("Upload a vehicle damage image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    temp_path = "temp.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    image = Image.open(temp_path).convert("RGB")
    st.image(image, caption="Uploaded Image", width=350)
    st.markdown("---")

    # -----------------------------
    # Image Analysis
    # -----------------------------
    def analyze_image(path):
        metadata = extract_metadata(path)
        damage_type, severity, cost_band, damage_conf, severity_conf = run_model_pipeline(path)
        tamper_label, tamper_conf = run_tamper_model(path)

        # ✅ Tamper Correction
        if tamper_conf < 0.6:
            tamper_label = "Authentic"
            tamper_conf = 1 - tamper_conf * 0.5

        fraud_label, fraud_conf = run_fraud_model(
            damage_conf=damage_conf,
            severity_conf=severity_conf,
            tamper_conf_input=tamper_conf,
            image_path=path
        )

        # Real photo correction
        if tamper_label.lower() == "authentic":
            fraud_label, fraud_conf = "Low", min(fraud_conf, 0.25)

        final_conf = calculate_claim_confidence(damage_conf, severity_conf, fraud_conf)
        report = generate_final_report(damage_type, severity, cost_band, fraud_conf, final_conf)

        return metadata, damage_type, severity, cost_band, damage_conf, severity_conf, tamper_label, tamper_conf, fraud_label, fraud_conf, final_conf, report

    metadata, damage_type, severity, cost_band, damage_conf, severity_conf, tamper_label, tamper_conf, fraud_label, fraud_conf, final_conf, report = analyze_image(temp_path)

    # -----------------------------
    # Summary
    # -----------------------------
    st.subheader("AI Analysis Summary")

    col1, col2 = st.columns(2)

    tamper_html = (
        f"<span class='authentic-text'>🟢 {tamper_label}</span>"
        if tamper_label.lower() == "authentic"
        else f"<span class='tampered-text'>🔴 {tamper_label}</span>"
    )

    with col1:
        st.markdown(f"""
        <div class='summary-box'>
        <p><b>Damage Type:</b> {damage_type} ({damage_conf*100:.1f}%)</p>
        <p><b>Severity:</b> {severity} ({severity_conf*100:.1f}%)</p>
        <p><b>Estimated Cost:</b> {cost_band}</p>
        <p><b>Tamper Status:</b> {tamper_html} ({tamper_conf*100:.1f}%)</p>
        </div>
        """, unsafe_allow_html=True)
        fraud_risk_visual(fraud_label, fraud_conf)

    with col2:
        conf_score = int(final_conf * 100)
        color = "#00b4d8" if conf_score > 80 else "#ffd166" if conf_score > 50 else "#ef476f"
        st.metric("Overall Claim Confidence", f"{conf_score}%")
        st.markdown(f"""
        <div class='conf-bar' style='--width:{conf_score}; --color:{color}'>
            <div class='conf-fill' style='--width:{conf_score}; --color:{color}'></div>
        </div>
        <p style='text-align:right; font-size:13px; margin-top:3px;'>{conf_score}% Confidence</p>
        """, unsafe_allow_html=True)

    # -----------------------------
    # Explainability
    # -----------------------------
    st.markdown("---")
    st.subheader("Explainability View")

    def create_ela_image(path, quality=90):
        img = Image.open(path).convert("RGB")
        temp_io = "ela_temp.jpg"
        img.save(temp_io, "JPEG", quality=quality)
        compressed = Image.open(temp_io)
        ela = np.abs(np.array(img, dtype=int) - np.array(compressed, dtype=int))
        ela = np.uint8(np.clip(ela * 10, 0, 255))
        return Image.fromarray(ela)

    ela_img = create_ela_image(temp_path)
    blend_factor = st.slider("Adjust AI Focus Intensity", 0.0, 1.0, 0.4, 0.05)
    heatmap_img = generate_heatmap_overlay(temp_path, blend_factor=blend_factor)

    c1, c2, c3 = st.columns(3)
    with c1: st.image(image, caption="Original Image", use_container_width=True)
    with c2: st.image(ela_img, caption="Error Level Analysis (ELA)", use_container_width=True)
    with c3: st.image(heatmap_img, caption="AI Focus Heatmap", use_container_width=True)

    # -----------------------------
    # Reasoning Summary
    # -----------------------------
    st.markdown("---")
    st.subheader("AI Reasoning Summary")

    reasoning_text = generate_reasoning_text(
        damage_type=damage_type,
        severity=severity,
        fraud_score=fraud_conf,
        cost_band=cost_band
    )
    st.markdown(f"<div class='summary-box'><b>{reasoning_text}</b></div>", unsafe_allow_html=True)

    # -----------------------------
    # Centered Refresh Button
    # -----------------------------
    st.markdown("<div class='center-button'>", unsafe_allow_html=True)
    if st.button("🔄 Analyze New Image", key="refresh_button"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state.clear()
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------
    # Footer
    # -----------------------------
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='footer'>ClaimEye © 2025 | Built by Vinay Shankar Adepu, Sreeshanth Reddy, B Vaishnavi, B Bharadwaj, B Ujwal</div>",
        unsafe_allow_html=True
    )

else:
    st.info("📤 Please upload an image to begin analysis.")
