
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import torch

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Foundation Model IDS",
    page_icon="🛡️",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset" / "raw"
MODEL_DIR = BASE / "models"
OUTPUT_DIR = BASE / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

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

COLUMNS = FEATURES + ["Label"]

# ---------------------------------------
# DASHBOARD DESIGN
# ---------------------------------------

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
    border: none;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🛡️ Foundation IDS")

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

# ---------------------------------------
# LOAD AND CLEAN DATASET
# ---------------------------------------

@st.cache_data
def load_dataset():
    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            "No CSV files found in dataset/raw"
        )

    frames = []

    for file in files:
        for chunk in pd.read_csv(
            file,
            chunksize=50000,
            encoding="latin1",
            low_memory=False
        ):
            chunk.columns = chunk.columns.str.strip()

            if not set(COLUMNS).issubset(chunk.columns):
                continue

            chunk = chunk[COLUMNS].copy()
            chunk = chunk.dropna(subset=["Label"])

            chunk["Label"] = (
                chunk["Label"].astype(str)
                .str.strip().str.upper()
                .apply(
                    lambda x: "BENIGN"
                    if x == "BENIGN" else "ATTACK"
                )
            )

            for col in FEATURES:
                chunk[col] = pd.to_numeric(
                    chunk[col], errors="coerce"
                )

            chunk = chunk.replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            chunk = chunk[
                (chunk[FEATURES] >= 0).all(axis=1)
            ]

            if len(chunk):
                frames.append(
                    chunk.sample(
                        min(1000, len(chunk)),
                        random_state=42
                    )
                )

    if not frames:
        raise ValueError("No usable dataset records.")

    data = pd.concat(
        frames, ignore_index=True
    ).drop_duplicates()

    return data

@st.cache_data
def prepare_data():
    data = load_dataset()

    train, test = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["Label"]
    )

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True)
    )

# ---------------------------------------
# SYNTHETIC DATA GENERATION
# ---------------------------------------

def generate_synthetic(train, count, epochs):
    from be_great import GReaT

    training_data = train.sample(
        min(500, len(train)),
        random_state=42
    ).copy()

    # Log transformation reduces large numeric values.
    training_data[FEATURES] = np.log1p(
        training_data[FEATURES]
    ).round(3)

    generator = GReaT(
        llm="distilgpt2",
        epochs=epochs,
        batch_size=4,
        save_steps=10000,
        experiment_dir=str(MODEL_DIR / "great"),
        report_to="none",
        use_cpu=True,
        fp16=False
    )

    generator.fit(training_data)

    synthetic = generator.sample(
        n_samples=count,
        k=4,
        max_length=256,
        device="cpu"
    )

    synthetic = synthetic[COLUMNS].copy()

    synthetic["Label"] = (
        synthetic["Label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    synthetic = synthetic[
        synthetic["Label"].isin(["BENIGN", "ATTACK"])
    ]

    for col in FEATURES:
        synthetic[col] = pd.to_numeric(
            synthetic[col], errors="coerce"
        )

        upper = np.log1p(train[col].max())

        synthetic[col] = synthetic[col].where(
            synthetic[col].between(0, upper)
        )

        synthetic[col] = np.expm1(synthetic[col])

    synthetic = synthetic.replace(
        [np.inf, -np.inf], np.nan
    ).dropna().drop_duplicates()

    if synthetic.empty:
        raise ValueError(
            "No valid synthetic records were generated."
        )

    synthetic.to_csv(
        OUTPUT_DIR / "synthetic_data.csv",
        index=False
    )

    return synthetic

# ---------------------------------------
# MODEL TRAINING AND EVALUATION
# ---------------------------------------

def evaluate(model, test, name):
    predictions = model.predict(test[FEATURES])
    actual = test["Label"]

    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predictions),
        "Precision": precision_score(
            actual, predictions,
            pos_label="ATTACK", zero_division=0
        ),
        "Recall": recall_score(
            actual, predictions,
            pos_label="ATTACK", zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predictions,
            pos_label="ATTACK", zero_division=0
        )
    }

def train_models():
    train, test = prepare_data()

    synthetic_path = OUTPUT_DIR / "synthetic_data.csv"

    if not synthetic_path.exists():
        raise FileNotFoundError(
            "Generate synthetic data first."
        )

    synthetic = pd.read_csv(synthetic_path)

    augmented = pd.concat(
        [train, synthetic],
        ignore_index=True
    )

    baseline = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    improved = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    baseline.fit(train[FEATURES], train["Label"])

    improved.fit(
        augmented[FEATURES],
        augmented["Label"]
    )

    joblib.dump(
        baseline, MODEL_DIR / "baseline.pkl"
    )

    joblib.dump(
        improved, MODEL_DIR / "augmented.pkl"
    )

    results = pd.DataFrame([
        evaluate(baseline, test, "Real Data Only"),
        evaluate(improved, test, "Real + Synthetic")
    ])

    results.to_csv(
        OUTPUT_DIR / "performance.csv",
        index=False
    )

    return results

# ---------------------------------------
# HOME PAGE
# ---------------------------------------

if page == "Home":
    st.title("🛡️ Foundation Model-Based IDS")

    st.subheader(
        "Synthetic Data Generation for Cybersecurity"
    )

    st.write("""
    This system uses a pretrained foundation model
    to generate synthetic network traffic records
    and evaluates their effect on intrusion detection.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset", "CICIDS2017")
    c2.metric("Foundation Model", "DistilGPT-2")
    c3.metric("IDS Classifier", "Random Forest")

    st.info("""
    Workflow:
    Real Dataset → Data Cleaning →
    Synthetic Data Generation →
    Model Training → Performance Evaluation →
    Intrusion Detection
    """)

    st.subheader("Project Objectives")

    st.write("""
    - Generate synthetic cybersecurity data using GenAI.
    - Train machine learning intrusion detection models.
    - Compare real-only and augmented training.
    - Identify normal and malicious network traffic.
    """)

# ---------------------------------------
# DATASET PAGE
# ---------------------------------------

elif page == "Dataset":
    st.title("📊 Cybersecurity Dataset")

    try:
        with st.spinner("Loading and cleaning data..."):
            data = load_dataset()
            train, test = prepare_data()

        c1, c2, c3 = st.columns(3)

        c1.metric("Sampled Records", len(data))
        c2.metric("Training Records", len(train))
        c3.metric("Testing Records", len(test))

        st.subheader("Dataset Preview")
        st.dataframe(data.head(100))

        st.subheader("Traffic Distribution")
        st.bar_chart(data["Label"].value_counts())

        st.subheader("Selected Network Features")
        st.write(FEATURES)

    except Exception as e:
        st.error(str(e))

# ---------------------------------------
# SYNTHETIC DATA PAGE
# ---------------------------------------

elif page == "Synthetic Data Generation":
    st.title("🧠 AI Synthetic Data Generation")

    st.write("""
    GReaT fine-tunes a pretrained DistilGPT-2
    foundation model on real network traffic
    training records.
    """)

    count = st.number_input(
        "Number of synthetic records",
        min_value=10,
        max_value=500,
        value=20,
        step=10
    )

    epochs = st.selectbox(
        "Training epochs",
        [1, 2, 3]
    )

    st.warning(
        "CPU training may take considerable time. "
        "The first run downloads the pretrained model."
    )

    if st.button("Generate Synthetic Data"):
        try:
            train, _ = prepare_data()

            with st.spinner(
                "Training foundation model and generating data..."
            ):
                synthetic = generate_synthetic(
                    train, int(count), epochs
                )

            st.success(
                f"Generated {len(synthetic)} valid records."
            )

        except Exception as e:
            st.exception(e)

    path = OUTPUT_DIR / "synthetic_data.csv"

    if path.exists():
        synthetic = pd.read_csv(path)

        st.metric("Valid Synthetic Records", len(synthetic))
        st.dataframe(synthetic)

        st.bar_chart(
            synthetic["Label"].value_counts()
        )

        st.download_button(
            "Download Synthetic Dataset",
            synthetic.to_csv(index=False),
            "synthetic_data.csv",
            "text/csv"
        )

# ---------------------------------------
# MODEL TRAINING PAGE
# ---------------------------------------

elif page == "Model Training":
    st.title("⚙️ IDS Model Training")

    st.write("""
    Model 1: Random Forest trained on real data.

    Model 2: Random Forest trained on real
    and AI-generated synthetic data.

    Both models are evaluated on the same
    untouched real test dataset.
    """)

    if st.button("Train IDS Models"):
        try:
            with st.spinner("Training both models..."):
                results = train_models()

            st.success("Both IDS models trained successfully.")
            st.dataframe(results)

        except Exception as e:
            st.exception(e)

# ---------------------------------------
# INTRUSION DETECTION PAGE
# ---------------------------------------

elif page == "Intrusion Detection":
    st.title("🚨 Network Intrusion Detection")

    model_path = MODEL_DIR / "augmented.pkl"

    if not model_path.exists():
        st.warning("Train the IDS models first.")

    else:
        model = joblib.load(model_path)

        uploaded = st.file_uploader(
            "Upload network traffic CSV",
            type=["csv"]
        )

        if uploaded is not None:
            try:
                data = pd.read_csv(
                    uploaded,
                    encoding="latin1",
                    low_memory=False
                )

                data.columns = data.columns.str.strip()

                missing = [
                    col for col in FEATURES
                    if col not in data.columns
                ]

                if missing:
                    st.error(
                        f"Missing required features: {missing}"
                    )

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
                        st.error("No valid traffic records.")

                    else:
                        result = data.loc[valid].copy()

                        result["Prediction"] = model.predict(x)

                        result["Confidence"] = (
                            model.predict_proba(x)
                            .max(axis=1) * 100
                        ).round(2)

                        attacks = (
                            result["Prediction"] == "ATTACK"
                        ).sum()

                        benign = (
                            result["Prediction"] == "BENIGN"
                        ).sum()

                        c1, c2, c3 = st.columns(3)

                        c1.metric("Total Records", len(result))
                        c2.metric("Normal Traffic", int(benign))
                        c3.metric("Detected Attacks", int(attacks))

                        if attacks > 0:
                            st.error(
                                "Potential malicious traffic detected!"
                            )
                        else:
                            st.success(
                                "No attacks predicted."
                            )

                        st.dataframe(result.head(1000))

                        st.download_button(
                            "Download Detection Results",
                            result.to_csv(index=False),
                            "detection_results.csv",
                            "text/csv"
                        )

            except Exception as e:
                st.exception(e)

# ---------------------------------------
# PERFORMANCE EVALUATION PAGE
# ---------------------------------------

elif page == "Performance Evaluation":
    st.title("📈 Model Performance Evaluation")

    path = OUTPUT_DIR / "performance.csv"

    if not path.exists():
        st.warning("Train both models first.")

    else:
        results = pd.read_csv(path)

        st.subheader("Evaluation Metrics")
        st.dataframe(results)

        st.bar_chart(
            results.set_index("Model")
        )

        baseline_f1 = results.iloc[0]["F1 Score"]
        augmented_f1 = results.iloc[1]["F1 Score"]

        difference = (
            augmented_f1 - baseline_f1
        ) * 100

        st.metric(
            "F1 Score Change",
            f"{difference:+.2f} percentage points"
        )

        if difference > 0:
            st.success(
                "Synthetic augmentation improved F1 "
                "in this experiment."
            )
        else:
            st.info(
                "Synthetic augmentation did not improve "
                "F1 in this experiment."
            )

        _, test = prepare_data()

        c1, c2 = st.columns(2)

        for column, filename, title in [
            (c1, "baseline.pkl", "Real Data Only"),
            (c2, "augmented.pkl", "Real + Synthetic")
        ]:
            with column:
                model = joblib.load(
                    MODEL_DIR / filename
                )

                predictions = model.predict(
                    test[FEATURES]
                )

                matrix = confusion_matrix(
                    test["Label"],
                    predictions,
                    labels=["BENIGN", "ATTACK"]
                )

                fig, ax = plt.subplots()

                sns.heatmap(
                    matrix,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["BENIGN", "ATTACK"],
                    yticklabels=["BENIGN", "ATTACK"],
                    ax=ax
                )

                ax.set_title(title)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")

                st.pyplot(fig)
                plt.close(fig)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Foundation Model-Based Cybersecurity IDS"
)