import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="PrEP Eligibility Clinical Decision Support",
    page_icon="🩺",
    layout="wide"
)

# Load the saved recommended model pipeline
@st.cache_resource
def load_model(model_path="models/B40077_B41098_recommended_model.pkl"):
    return joblib.load(model_path)

st.title("🩺 PrEP Eligibility Screening & Clinical Decision Support")
st.markdown(
    "This prototype embeds **`B40077_B41098_recommended_model.pkl`** to assist clinicians "
    "in evaluating HIV Pre-Exposure Prophylaxis (PrEP) eligibility during client intake."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file `B40077_B41098_recommended_model.pkl` not found. "
        "Please ensure the `.pkl` file is in the same directory as `app.py`."
    )
    st.stop()

st.divider()

# ==============================================================================
# A. USER INPUTS
# ==============================================================================
st.header("1. Client Intake & Behavioral Risk Inputs")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics")
    age = st.number_input("Age (Years)", min_value=15, max_value=90, value=27, step=1)
    sex_at_birth = st.selectbox("Sex at Birth", options=["Female", "Male"])
    pop_category = st.selectbox(
        "Population Category",
        options=[
            "1 (SW)", "2 (MSM)", "3 (PWID)", "4 (TG)", "5 (PIP)",
            "6 (FF)", "7 (NIDU)", "8 (BF)", "9 (PW)", "10 (UF)",
            "11 (DC)", "12 (AGYW)", "13 (BB)", "14 (CSW)", "15 (MW)",
            "16 (TKR)", "18 (PWD)", "19 (ABYM)", "Other PP"
        ],
        index=10  # Default to 11 (DC)
    )

with col2:
    st.subheader("Sexual & Partner History")
    sr1_active = st.radio("Sexually active in past 6 months? (SR1)", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    sr2_condomless = st.radio("Sexual intercourse without a condom? (SR2)", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    partner_unknown = st.selectbox("Sex partner of unknown HIV status?", options=["Yes", "No", "Dont Know"])
    partner_multiple = st.selectbox("Sex partner with multiple sexual partners?", options=["Yes", "No", "Dont Know"])
    sr5_partner_hiv = st.selectbox("Sex partner living with HIV? (SR5)", options=["Yes", "No", "Dont Know"])
    partner_high_risk = st.selectbox("Sex partner belongs to high-risk group?", options=["Yes", "No", "Dont Know"])

with col3:
    st.subheader("Clinical Symptoms & Requests")
    sti_symptom = st.radio(
        "Any STI symptoms in past 6 months? (Discharge / Ulcers / Sores)",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    used_pep_3x = st.radio(
        "Used PEP 3 or more times in past 12 months?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    shared_injecting = st.radio(
        "Used shared injecting materials in past 6 months? (SR19)",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )
    requesting_prep = st.radio(
        "Client actively requesting PrEP?",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

# Consistency check warning (mirrors Part A validity rule)
if sr1_active == 0 and sr2_condomless == 1:
    st.warning(
        "⚠️ **Data Validity Notice:** Client reported no sexual activity in the past 6 months (`SR1 = No`) "
        "but reported condomless sex (`SR2 = Yes`). In accordance with Part A cleaning rules, `SR1` is automatically "
        "updated to `Yes` for scoring."
    )
    sr1_active = 1

# Assemble single-row input DataFrame matching the model's training schema
input_data = pd.DataFrame([{
    "Age": age,
    "Sex_at_birth": sex_at_birth,
    "Pop_Category": pop_category,
    "SR1_Sexually_active_6m": sr1_active,
    "SR2_Sex_without_condom": sr2_condomless,
    "Partner_unknown_HIV": partner_unknown,
    "Partner_multiple_partners": partner_multiple,
    "SR5_Partner_HIV_positive": sr5_partner_hiv,
    "Partner_high_risk_group": partner_high_risk,
    "STI_Symptom": sti_symptom,
    "Used_PEP_3x_12m": used_pep_3x,
    "SR19_Shared_injecting": shared_injecting,
    "Client_requesting_PrEP": requesting_prep
}])

# Optional threshold slider for operational sensitivity control
threshold = st.sidebar.slider(
    "Decision Threshold (Sensitivity vs. Specificity)",
    min_value=0.10, max_value=0.90, value=0.50, step=0.05,
    help="Lower thresholds increase sensitivity (fewer eligible clients missed)."
)

st.divider()

# ==============================================================================
# B. PREDICTION OUTPUT
# ==============================================================================
if st.button("🔍 Evaluate PrEP Eligibility", type="primary"):
    # Generate probability and binary classification
    prob_eligible = float(model.predict_proba(input_data)[0, 1])
    pred_class = int(prob_eligible >= threshold)

    st.header("2. Model Prediction Output")
    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            label="Predicted Status",
            value="ELIGIBLE FOR PrEP" if pred_class == 1 else "NOT ELIGIBLE"
        )
    with m2:
        st.metric(
            label="Eligibility Probability",
            value=f"{prob_eligible * 100:.1f}%"
        )
    with m3:
        risk_tier = "High Priority" if prob_eligible >= 0.80 else ("Moderate Priority" if prob_eligible >= threshold else "Low Risk")
        st.metric(label="Screening Risk Tier", value=risk_tier)

    st.progress(min(max(prob_eligible, 0.0), 1.0))

    # ==========================================================================
    # C. RECOMMENDATION PANEL
    # ==========================================================================
    st.header("3. Clinical Recommendation Panel")

    # Identify active clinical triggers for explainability
    triggers = []
    if requesting_prep == 1:
        triggers.append("Client actively requesting PrEP")
    if sr5_partner_hiv == "Yes":
        triggers.append("Partner living with HIV (Serodiscordant)")
    if partner_unknown in ["Yes", "Dont Know"]:
        triggers.append(f"Partner HIV status: {partner_unknown}")
    if sr2_condomless == 1:
        triggers.append("Condomless sexual intercourse reported")
    if sti_symptom == 1:
        triggers.append("Recent STI symptoms reported")
    if used_pep_3x == 1:
        triggers.append("Repeated PEP use (≥3 times in 12 months)")
    if shared_injecting == 1:
        triggers.append("Shared injecting materials reported")

    if pred_class == 1:
        st.success("### ✅ Recommended Action: Initiate PrEP Clinical Protocol")
        st.markdown(
            "**Next Steps for Clinician:**\n"
            "1. **Confirm HIV-Negative Status:** Perform a rapid HIV test on the same day before dispensing PrEP.\n"
            "2. **Baseline Lab Screening:** Assess renal function (serum creatinine/eGFR) and Hepatitis B surface antigen (HBsAg) per national guidelines.\n"
            "3. **Counseling & Dispensing:** Provide adherence counseling, risk-reduction education, condoms, and an initial 30-day PrEP supply.\n"
            "4. **Follow-Up:** Schedule a 1-month follow-up visit for side-effect review and repeat HIV testing."
        )
    else:
        st.info("### ℹ️ Recommended Action: Standard HIV Prevention & Re-Screening")
        st.markdown(
            "**Next Steps for Clinician:**\n"
            "1. **Preventive Counseling:** Provide HIV risk-reduction counseling, free condoms, and lubricants.\n"
            "2. **PEP Assessment:** If a high-risk exposure occurred within the last **72 hours**, evaluate immediately for Post-Exposure Prophylaxis (PEP) rather than PrEP.\n"
            "3. **Clinician Override:** Remember that algorithmic screening supports—never replaces—clinical judgment. Override if unrecorded risk factors exist."
        )

    if triggers:
        st.markdown("**Key Risk Factors Flagged in This Session:**")
        for t in triggers:
            st.markdown(f"- {t}")
    else:
        st.markdown("**Key Risk Factors Flagged:** None of the primary behavioral/clinical triggers were selected.")
