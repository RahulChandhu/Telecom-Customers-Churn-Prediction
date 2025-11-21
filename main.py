import streamlit as st
import pandas as pd
from prediction_helper import load_artifacts, predict_churn

st.set_page_config(
    page_title="Telecom Churn Prediction",
    layout="wide",
    page_icon="📱"
)

model, scaler, features = load_artifacts()

# --- HEADER ---
st.markdown("""
<div style="background-color:#4B8BF4; padding:18px; border-radius:10px;">
<h2 style="color:white; margin:0; text-align:center;">📱 Telecom Customer Churn Prediction</h2>
</div>
""", unsafe_allow_html=True)

st.write("Enter feature values using the sliders or type the exact number.")

# --- UI FEATURE GROUPING ---
rev_features = [f for f in features if "arpu" in f.lower() or "revenue" in f.lower()]
usage_features = [f for f in features if "mou" in f.lower() or "vol" in f.lower()]
other_features = [f for f in features if f not in rev_features + usage_features]

def slider_and_input(label):
    col1, col2 = st.columns([3, 1])
    with col1:
        slider_val = st.slider(label, min_value=0.0, max_value=10000.0, value=0.0, step=0.1)
    with col2:
        manual_val = st.number_input(f"{label} (type)", value=slider_val)
    return manual_val


# --- SIDEBAR ---
st.sidebar.header("⚙️ Controls")
do_predict = st.sidebar.button("Predict Churn")


# --- MAIN INPUT SECTION ---
st.subheader("📊 Revenue / ARPU Features")
inputs = {}
for f in rev_features:
    inputs[f] = slider_and_input(f)

st.subheader("📡 Usage (MOU / Data Volume) Features")
for f in usage_features:
    inputs[f] = slider_and_input(f)

st.subheader("📁 Other Features")
for f in other_features:
    inputs[f] = slider_and_input(f)


# --- PREDICTION ---
if do_predict:
    df = pd.DataFrame([inputs])
    prob, pred = predict_churn(df)

    st.markdown("---")
    st.subheader("🔍 Prediction Result")

    if pred == 1:
        st.markdown(f"""
        <div style="padding:20px; border-radius:12px; background-color:#ffcccc;">
            <h3 style="color:#b30000;">⚠️ High Risk of Churn</h3>
            <p style="font-size:18px;"><b>Churn Probability:</b> {prob:.4f}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="padding:20px; border-radius:12px; background-color:#ccffdd;">
            <h3 style="color:#006600;">✔ Customer Likely to Stay</h3>
            <p style="font-size:18px;"><b>Churn Probability:</b> {prob:.4f}</p>
        </div>
        """, unsafe_allow_html=True)
