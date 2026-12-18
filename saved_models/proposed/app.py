import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import streamlit as st
import numpy as np
import json
import pandas as pd
from pathlib import Path
from src.inference import ModelPredictor

st.set_page_config(
    page_title="EZ Trading Agent",
    page_icon="📈",
    layout="wide"
)

st.title("📈 EZ Trading Agent")
st.subheader("AI-Based Stock Market Direction Prediction")

st.write("Upload a dataset containing 30 rows and 9 features.")

@st.cache_resource
def load_predictor():
    return ModelPredictor()

try:
    predictor = load_predictor()
    st.success("AI Model Loaded Successfully")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload input file (JSON or CSV)",
    type=["json", "csv"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".json"):
            raw_data = json.loads(
                uploaded_file.getvalue().decode("utf-8")
            )
        else:
            raw_data = pd.read_csv(uploaded_file).values

        raw_input = np.asarray(raw_data, dtype=np.float32)

        if raw_input.shape != (30, 9):
            st.error("File must contain exactly 30 rows and 9 features.")
        else:
            if st.button("Predict Market Direction"):
                result = predictor.predict(raw_input)

                st.divider()
                st.subheader("Prediction Results")

                col1, col2, col3 = st.columns(3)

                col1.metric("Market Direction", result["prediction"])
                col2.metric(
                    "Confidence",
                    f'{result["confidence"] * 100:.2f}%'
                )
                col3.metric(
                    "Inference Time",
                    f'{result["latency_ms"]:.2f} ms'
                )

                st.write(
                    "Probability UP:",
                    f'{result["probability_up"] * 100:.2f}%'
                )

                st.subheader("AI Explanation")

                features = result["explanation"]["top_features"]
                feature_df = pd.DataFrame(features)

                st.bar_chart(
                    feature_df.set_index("feature")["importance"]
                )

                st.write("Important Time Steps:")
                st.write(
                    result["explanation"]
                    ["important_time_steps_zero_based"]
                )

                st.caption(result["explanation"]["note"])

    except Exception as e:
        st.error(f"Prediction Error: {e}")
else:
    st.info("Please upload your 30 × 9 feature dataset.")
