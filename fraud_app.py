import io
import os
import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import joblib
except Exception:
    joblib = None

st.set_page_config(page_title="Fintech Fraud Detection App", page_icon="💳", layout="wide")

REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

MODEL_PATH = "fraud_model.pkl"
THRESHOLD_PATH = "threshold.json"
DEFAULT_THRESHOLD = 0.24


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b not in [0, 0.0] else 0.0


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["origin_delta"] = out["oldbalanceOrg"] - out["newbalanceOrig"]
    out["dest_delta"] = out["newbalanceDest"] - out["oldbalanceDest"]
    out["amount_to_origin_balance_ratio"] = [
        safe_div(a, b) for a, b in zip(out["amount"], out["oldbalanceOrg"])
    ]
    out["is_balance_error_orig"] = (
        np.abs((out["oldbalanceOrg"] - out["amount"]) - out["newbalanceOrig"]) > 1
    ).astype(int)
    out["is_balance_error_dest"] = (
        np.abs((out["oldbalanceDest"] + out["amount"]) - out["newbalanceDest"]) > 1
    ).astype(int)
    out["is_high_amount"] = (out["amount"] > out["amount"].median()).astype(int)
    return out


@st.cache_resource
def load_model_and_threshold() -> Tuple[Optional[object], float]:
    model = None
    threshold = DEFAULT_THRESHOLD

    if joblib is not None and os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
        except Exception:
            model = None

    if os.path.exists(THRESHOLD_PATH):
        try:
            with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
                payload = json.load(f)
                threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
        except Exception:
            threshold = DEFAULT_THRESHOLD

    return model, threshold


def heuristic_fraud_probability(df: pd.DataFrame) -> np.ndarray:
    x = add_engineered_features(df)

    transaction_risk = x["type"].astype(str).str.upper().map(
        {
            "TRANSFER": 1.0,
            "CASH_OUT": 0.85,
            "PAYMENT": 0.20,
            "DEBIT": 0.15,
            "CASH_IN": 0.05,
        }
    ).fillna(0.25)

    score = (
        1.8 * np.log1p(x["amount"].clip(lower=0)) / 12
        + 1.2 * x["is_balance_error_orig"]
        + 1.0 * x["is_balance_error_dest"]
        + 0.8 * np.clip(x["amount_to_origin_balance_ratio"], 0, 5)
        + 0.6 * transaction_risk
        + 0.4 * (x["origin_delta"].clip(lower=0) > x["amount"] * 0.9).astype(int)
    )

    probability = 1 / (1 + np.exp(-(score - 2.6)))
    return np.clip(probability, 0.001, 0.999)


def predict_scores(df: pd.DataFrame) -> pd.DataFrame:
    model, threshold = load_model_and_threshold()
    scored = df.copy()

    if model is not None:
        try:
            probs = model.predict_proba(scored)[:, 1]
        except Exception:
            scored_fe = add_engineered_features(scored)
            probs = heuristic_fraud_probability(scored_fe)
    else:
        scored_fe = add_engineered_features(scored)
        probs = heuristic_fraud_probability(scored_fe)

    scored["fraud_probability"] = probs
    scored["prediction"] = np.where(scored["fraud_probability"] >= threshold, "Fraud", "Legitimate")
    scored["risk_band"] = pd.cut(
        scored["fraud_probability"],
        bins=[0, 0.25, 0.60, 1.0],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    return scored


def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return len(missing) == 0, missing


st.title("💳 Fintech Fraud Detection Application")
st.caption("Interactive fraud scoring dashboard for single transactions and bulk uploads.")

with st.sidebar:
    st.header("Configuration")
    model, threshold = load_model_and_threshold()
    st.metric("Decision Threshold", f"{threshold:.2f}")
    st.write("Model status:", "Loaded fraud_model.pkl" if model is not None else "Using built-in scoring logic")
    st.info("Place fraud_model.pkl and threshold.json in the same folder as this file.")

single_tab, batch_tab, about_tab = st.tabs(["Single Transaction", "Batch Scoring", "About App"])

with single_tab:
    st.subheader("Score One Transaction")

    col1, col2, col3 = st.columns(3)
    with col1:
        step = st.number_input("Step", min_value=1, value=1)
        txn_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"])
        amount = st.number_input("Amount", min_value=0.0, value=5000.0, step=100.0)
    with col2:
        oldbalanceOrg = st.number_input("Old Balance Origin", min_value=0.0, value=12000.0, step=100.0)
        newbalanceOrig = st.number_input("New Balance Origin", min_value=0.0, value=7000.0, step=100.0)
    with col3:
        oldbalanceDest = st.number_input("Old Balance Destination", min_value=0.0, value=500.0, step=100.0)
        newbalanceDest = st.number_input("New Balance Destination", min_value=0.0, value=5500.0, step=100.0)

    if st.button("Predict Fraud Risk", type="primary"):
        input_df = pd.DataFrame(
            [{
                "step": step,
                "type": txn_type,
                "amount": amount,
                "oldbalanceOrg": oldbalanceOrg,
                "newbalanceOrig": newbalanceOrig,
                "oldbalanceDest": oldbalanceDest,
                "newbalanceDest": newbalanceDest,
            }]
        )
        result = predict_scores(input_df).iloc[0]
        p = float(result["fraud_probability"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud Probability", f"{p:.2%}")
        m2.metric("Prediction", result["prediction"])
        m3.metric("Risk Band", str(result["risk_band"]))

        st.progress(min(max(p, 0.0), 1.0))

with batch_tab:
    st.subheader("Upload CSV for Batch Scoring")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        ok, missing = validate_columns(df)

        if not ok:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            scored = predict_scores(df)

            top1, top2, top3 = st.columns(3)
            top1.metric("Total Transactions", f"{len(scored):,}")
            top2.metric("Flagged as Fraud", f"{(scored['prediction'] == 'Fraud').sum():,}")
            top3.metric("Average Fraud Probability", f"{scored['fraud_probability'].mean():.2%}")

            st.dataframe(scored, use_container_width=True)

            output = io.BytesIO()
            scored.to_csv(output, index=False)
            st.download_button(
                label="Download Scored CSV",
                data=output.getvalue(),
                file_name="scored_transactions.csv",
                mime="text/csv",
            )

with about_tab:
    st.write("This app scores transactions for fraud risk using your saved model if available.")