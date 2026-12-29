from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
OUTPUT_DIR = BASE / "outputs"

st.set_page_config(
    page_title="Foundation Model IDS",
    page_icon="🛡️",
    layout="wide"
)

FEATURES = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow IAT Mean"
]

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #111c30;
}
h1, h2, h3 {
    color: #38bdf8 !important;
}
.stButton > button {
    background-color: #0369a1;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Foundation IDS")
st.sidebar.caption("Online Demonstration")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset",
        "Synthetic Data Generation",
        "Model Training",
        "Intrusion Detection",
        "Performance Evaluation"
    ]
)

@st.cache_resource
def load_model(filename):
    return joblib.load(MODEL_DIR / filename)

if page == "Home":
    st.title("Foundation Model-Based IDS")
    st.subheader("Synthetic Data Generation for Cybersecurity")

    st.write("""
    This project uses Generative AI to generate synthetic
    network traffic data and evaluates its impact on
    cybersecurity intrusion detection.
    """)

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset", "CICIDS2017")
    c2.metric("Foundation Model", "DistilGPT-2")
    c3.metric("Classifier", "Random Forest")

    st.info("""
    Real Dataset → Data Preprocessing →
    Synthetic Data Generation → Model Training →
    Performance Evaluation → Intrusion Detection
    """)

    st.subheader("Project Objectives")
    st.write("""
    - Generate synthetic cybersecurity data using GenAI.
    - Train intrusion detection models.
    - Compare real and augmented training data.
    - Detect potential malicious network traffic.
    """)

    st.warning("""
    This online demonstration uses previously trained
    models and saved experimental results.
    Full AI training is available in the local implementation.
    """)

elif page == "Dataset":
    st.title("Cybersecurity Dataset")

    c1, c2, c3 = st.columns(3)
    c1.metric("Sampled Records", "45,458")
    c2.metric("Training Records", "36,366")
    c3.metric("Testing Records", "9,092")

    st.write("Dataset: CICIDS2017")
    st.subheader("Selected Network Features")
    st.dataframe(pd.DataFrame({"Features": FEATURES}))

    st.info("""
    These counts are from the original local experiment.
    The complete raw dataset is not hosted online.
    """)

elif page == "Synthetic Data Generation":
    st.title("AI Synthetic Data Generation")

    st.write("""
    GReaT and DistilGPT-2 were used to generate
    synthetic network traffic records.
    """)

    synthetic = pd.read_csv(
        OUTPUT_DIR / "synthetic_data.csv"
    )

    st.metric("Generated Records", len(synthetic))
    st.dataframe(synthetic)
    st.bar_chart(synthetic["Label"].value_counts())

    st.download_button(
        "Download Synthetic Dataset",
        synthetic.to_csv(index=False),
        "synthetic_data.csv",
        "text/csv"
    )

    st.info("Displaying previously generated synthetic data.")
    st.warning("""
    Synthetic data is experimental and may contain
    unrealistic network feature values.
    """)

elif page == "Model Training":
    st.title("IDS Model Training")

    st.subheader("Model 1: Real Data Only")
    st.write("Random Forest trained using real network traffic.")

    st.subheader("Model 2: Real + Synthetic Data")
    st.write("Random Forest trained using augmented data.")

    st.success("Previously trained models are available.")

    results = pd.read_csv(
        OUTPUT_DIR / "performance.csv"
    )

    st.dataframe(results)
    st.info("Model retraining is available in the local version.")

elif page == "Intrusion Detection":
    st.title("Network Intrusion Detection")

    choice = st.selectbox(
        "Select IDS Model",
        ["Real Data Only", "Real + Synthetic"]
    )

    filename = (
        "baseline.pkl"
        if choice == "Real Data Only"
        else "augmented.pkl"
    )

    uploaded = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"]
    )

    st.caption("Upload a CSV containing the eight required network features.")

    with st.expander("Required CSV Columns"):
        st.write(FEATURES)

    if uploaded is not None:
        try:
            if uploaded.size > 20 * 1024 * 1024:
                st.error("Please upload a CSV smaller than 20 MB.")
                st.stop()

            model = load_model(filename)

            data = pd.read_csv(
                uploaded,
                encoding="latin1",
                nrows=100001
            )

            if len(data) > 100000:
                st.error("Please upload at most 100,000 records.")
                st.stop()

            data.columns = data.columns.str.strip()

            missing = [
                col for col in FEATURES
                if col not in data.columns
            ]

            if missing:
                st.error(f"Missing columns: {missing}")

            else:
                x = data[FEATURES].apply(
                    pd.to_numeric, errors="coerce"
                )

                x = x.replace(
                    [np.inf, -np.inf], np.nan
                )

                valid = (
                    x.notna().all(axis=1)
                    & (x >= 0).all(axis=1)
                )

                x = x.loc[valid]

                if x.empty:
                    st.error("No valid network records.")

                else:
                    result = data.loc[valid].copy()
                    result["Prediction"] = model.predict(x)

                    result["Confidence"] = (
                        model.predict_proba(x).max(axis=1)
                        * 100
                    ).round(2)

                    attacks = (
                        result["Prediction"] == "ATTACK"
                    ).sum()

                    benign = (
                        result["Prediction"] == "BENIGN"
                    ).sum()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Records", len(result))
                    c2.metric("Predicted Normal", int(benign))
                    c3.metric("Predicted Attacks", int(attacks))

                    if attacks > 0:
                        st.error("Potential malicious traffic detected!")
                    else:
                        st.success("No attacks predicted.")

                    st.bar_chart(
                        result["Prediction"].value_counts()
                    )

                    st.dataframe(result.head(1000))

                    st.download_button(
                        "Download Detection Results",
                        result.to_csv(index=False),
                        "detection_results.csv",
                        "text/csv"
                    )

        except Exception as e:
            st.error(str(e))

elif page == "Performance Evaluation":
    st.title("Model Performance Evaluation")

    results = pd.read_csv(
        OUTPUT_DIR / "performance.csv"
    )

    st.dataframe(results)

    st.bar_chart(
        results.set_index("Model"),
        stack=False
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Real Data Accuracy",
        f"{results.iloc[0]['Accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Augmented Accuracy",
        f"{results.iloc[1]['Accuracy'] * 100:.2f}%"
    )

    difference = (
        results.iloc[1]["F1 Score"]
        - results.iloc[0]["F1 Score"]
    ) * 100

    st.metric(
        "F1 Score Change",
        f"{difference:+.2f} percentage points"
    )

    if difference > 0:
        st.success("Synthetic augmentation improved F1.")
    else:
        st.info("""
        Synthetic augmentation did not improve
        F1 in the original experiment.
        """)

    st.caption("Results from the original local experiment.")

st.sidebar.markdown("---")
st.sidebar.caption("Foundation Model-Based Cybersecurity IDS")
