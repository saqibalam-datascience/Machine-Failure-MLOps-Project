"""Streamlit web app for machine failure prediction."""

import os

import pandas as pd
import requests
import streamlit as st

from machine_failure.config import load_config

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

cfg_features = load_config()["features"]
default_feature_cols = cfg_features["categorical_cols"] + cfg_features["numeric_cols"]

st.set_page_config(page_title="Machine Failure Monitor", layout="centered")
st.title("Machine Failure Monitor")
st.write("Check machine failure risk from sensor readings or batch CSV files.")

active_cols = list(default_feature_cols)
with st.sidebar:
    st.subheader("API Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=25).json()
        active_cols = health.get("feature_cols", default_feature_cols)
        st.success(f"Connected (threshold: {health['threshold']})")
    except Exception:
        st.error(f"Cannot reach API at {API_URL}")
        st.code("uv run uvicorn app.api:app --reload", language="bash")

tab_single, tab_batch = st.tabs(["Single Check", "Batch CSV"])

with tab_single:
    with st.form("sensor_form"):
        col1, col2 = st.columns(2)
        payload = {}
        torque = None

        with col1:
            if "type" in active_cols:
                payload["type"] = st.selectbox("Machine Type", ["L", "M", "H"], index=1)
            if "air_temperature" in active_cols:
                payload["air_temperature"] = st.number_input("Air Temperature (K)", value=298.9, step=0.5)
            if "process_temperature" in active_cols:
                payload["process_temperature"] = st.number_input("Process Temperature (K)", value=310.6, step=0.5)
        with col2:
            if "rotational_speed" in active_cols:
                payload["rotational_speed"] = st.number_input("Rotational Speed (rpm)", value=1679.0, min_value=1.0, step=10.0)
            if "torque" in active_cols:
                torque = st.number_input("Torque (Nm)", value=35.8, min_value=0.0, step=1.0)
            if "tool_wear" in active_cols:
                payload["tool_wear"] = st.number_input("Tool Wear (min)", value=14.0, min_value=0.0, step=5.0)

        missing_torque = st.checkbox("Torque reading missing") if "torque" in active_cols else False
        submitted = st.form_submit_button("Run Prediction")

    if submitted:
        if "torque" in active_cols:
            payload["torque"] = None if missing_torque else torque
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=60)
            if resp.status_code != 200:
                st.error(f"Input error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
            else:
                res = resp.json()
                c1, c2, c3 = st.columns(3)
                c1.metric("Failure Probability", f"{res['failure_probability']:.2%}")
                c2.metric("Status", "FAILURE" if res["prediction"] == 1 else "NORMAL")
                c3.metric("Risk Level", res["risk_level"])

                if res["prediction"] == 1:
                    st.error("High failure risk detected. Schedule maintenance.")
                else:
                    st.success("Normal operation. No failure predicted.")
        except Exception as err:
            st.error(f"Request failed: {err}")

with tab_batch:
    uploaded = st.file_uploader("Upload sensor CSV", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        st.write(f"Loaded {len(df_in)} rows. Preview:")
        st.dataframe(df_in.head())

        if st.button("Predict Batch"):
            missing_cols = [c for c in active_cols if c not in df_in.columns]
            if missing_cols:
                st.error(f"Missing required columns: {missing_cols}")
            else:
                records = (
                    df_in[active_cols]
                    .astype(object)
                    .where(pd.notna(df_in[active_cols]), None)
                    .to_dict(orient="records")
                )
                try:
                    resp = requests.post(f"{API_URL}/predict/batch", json=records, timeout=60)
                    if resp.status_code != 200:
                        st.error(f"Batch error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
                    else:
                        preds_df = pd.DataFrame(resp.json())
                        out_df = pd.concat([df_in.reset_index(drop=True), preds_df], axis=1)

                        failures = int((out_df["prediction"] == 1).sum())
                        st.write(f"Scored {len(out_df)} rows. Predicted failures: {failures}.")
                        st.dataframe(out_df.head(25))
                        st.download_button(
                            "Download CSV",
                            out_df.to_csv(index=False),
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
                except Exception as err:
                    st.error(f"Request failed: {err}")
