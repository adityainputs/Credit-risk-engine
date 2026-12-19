import os
import requests
import streamlit as st

try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Credit Risk Engine", layout="centered")
st.title("Credit Risk & Explainability Engine")

with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        person_age = st.number_input("Age", min_value=18, max_value=100, value=24)
        person_income = st.number_input("Annual Income ($)", min_value=1000.0, value=32000.0, step=1000.0)
        person_home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
        emp_missing = st.checkbox("Employment length unknown", value=False)
        person_emp_length = st.number_input("Employment Length (years)", min_value=0.0, max_value=60.0, value=2.0)
        cb_person_default_on_file = st.selectbox("Prior Default on File", ["N", "Y"])
    with col2:
        loan_intent = st.selectbox(
            "Loan Intent",
            ["MEDICAL", "EDUCATION", "PERSONAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
        )
        loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"], index=3)
        loan_amnt = st.number_input("Loan Amount ($)", min_value=500.0, value=15000.0, step=500.0)
        loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=40.0, value=16.2)
        cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, max_value=80, value=3)

    submitted = st.form_submit_button("Score Application")

if submitted:
    payload = {
        "person_age": int(person_age),
        "person_income": float(person_income),
        "person_home_ownership": person_home_ownership,
        "person_emp_length": None if emp_missing else float(person_emp_length),
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": float(loan_amnt),
        "loan_int_rate": float(loan_int_rate),
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": int(cb_person_cred_hist_length),
    }
    with st.spinner("Scoring application... (first request after idle can take up to 90s to wake the API)"):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=120)
            except requests.exceptions.Timeout:
                st.warning("The backend API is waking up from sleep. Please click **Score Application** again in a few seconds.")
                st.stop()
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not reach the API: {exc}")
                st.stop()

    if resp.status_code == 200:
            data = resp.json()
            st.session_state["last_request_id"] = data["request_id"]

            m1, m2, m3 = st.columns([1, 1, 1.6])
            m1.metric("Default Probability", f"{data['default_probability']:.2%}")
            m2.metric("Risk Tier", data["risk_tier"])
            decision_label = "REVIEW / REJECT" if data["decision"] == "REVIEW_OR_REJECT" else data["decision"]
            m3.metric("Decision", decision_label)
            st.caption(f"Request ID: `{data['request_id']}` | Latency: `{data['latency_ms']} ms`")

            st.subheader("Top 3 SHAP Risk Drivers")
            for driver in data["top_risk_drivers"]:
                sign = "+" if driver["shap_impact"] >= 0 else ""
                st.write(f"- **{driver['feature']}**: `{sign}{driver['shap_impact']}` ({driver['direction']})")
    else:
            st.error(f"API returned {resp.status_code}: {resp.text}")

if "last_request_id" in st.session_state:
    st.divider()
    st.subheader("Record Ground-Truth Feedback")
    actual = st.radio("Actual Outcome", [0, 1], format_func=lambda x: "0 - Paid" if x == 0 else "1 - Defaulted", horizontal=True)
    notes = st.text_input("Notes (optional)", value="Logged from Streamlit UI")
    if st.button("Submit Feedback"):
        fb = requests.post(
            f"{API_URL}/feedback",
            json={"request_id": st.session_state["last_request_id"], "actual_default": actual, "notes": notes},
            timeout=10,
        )
        if fb.status_code == 200:
            st.success("Feedback recorded in PostgreSQL.")
        else:
            st.error(f"Feedback failed ({fb.status_code}): {fb.text}")