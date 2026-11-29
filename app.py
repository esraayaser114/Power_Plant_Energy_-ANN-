from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st


# -------------------- Page configuration --------------------
st.set_page_config(
    page_title="Power Plant AI | Energy Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Resolve artifact paths relative to this file, not the terminal's current directory.
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "power_plant_weights.npz"

FEATURES = ["AT", "V", "AP", "RH"]

# Observed feature ranges in the Combined Cycle Power Plant dataset.
FEATURE_INFO = {
    "AT": {
        "label": "Ambient Temperature",
        "unit": "°C",
        "min": 1.81,
        "max": 37.11,
        "default": 19.65,
        "description": "Surrounding air temperature.",
    },
    "V": {
        "label": "Exhaust Vacuum",
        "unit": "cm Hg",
        "min": 25.36,
        "max": 81.56,
        "default": 54.31,
        "description": "Exhaust vacuum measured at the turbine.",
    },
    "AP": {
        "label": "Ambient Pressure",
        "unit": "mbar",
        "min": 992.89,
        "max": 1033.30,
        "default": 1013.26,
        "description": "Atmospheric pressure around the plant.",
    },
    "RH": {
        "label": "Relative Humidity",
        "unit": "%",
        "min": 25.56,
        "max": 100.16,
        "default": 73.31,
        "description": "Relative humidity of the ambient air.",
    },
}

# These are the evaluation metrics supplied for the trained model.
MODEL_METRICS = {
    "R² Score": "93.64%",
    "MAE": "3.43 MW",
    "RMSE": "4.37 MW",
    "MSE": "19.06",
}


# -------------------- Custom styling --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #07111f;
        --panel: rgba(15, 31, 49, 0.88);
        --border: rgba(142, 190, 218, 0.17);
        --text: #edf6ff;
        --muted: #a8bdcf;
        --cyan: #58e0e5;
        --blue: #4d9fff;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        color: var(--text);
        background:
            radial-gradient(circle at 82% 0%, rgba(30, 190, 205, 0.13), transparent 26rem),
            radial-gradient(circle at 0% 35%, rgba(54, 111, 198, 0.10), transparent 24rem),
            linear-gradient(140deg, #07111f 0%, #0a1b2b 58%, #0b2534 100%);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #081523 0%, #0d2436 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * { color: var(--text); }

    h1, h2, h3 { color: #f5faff !important; letter-spacing: -0.025em; }
    p, label, .stCaption { color: var(--muted); }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.3rem;
        border: 1px solid rgba(88, 224, 229, 0.25);
        border-radius: 26px;
        background: linear-gradient(115deg, rgba(18, 48, 70, 0.96), rgba(10, 29, 46, 0.90));
        box-shadow: 0 22px 65px rgba(0, 0, 0, 0.24);
        margin-bottom: 1.5rem;
    }
    .hero:after {
        content: "⚡";
        position: absolute;
        right: 4%;
        top: 3%;
        font-size: 7rem;
        opacity: 0.07;
        transform: rotate(10deg);
    }
    .eyebrow {
        color: var(--cyan);
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.18em;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: clamp(2.1rem, 4.2vw, 3.5rem);
        font-weight: 800;
        line-height: 1.08;
        margin: 0.65rem 0;
    }
    .hero-sub {
        color: #c5d8e6;
        font-size: 1.02rem;
        line-height: 1.75;
        max-width: 760px;
    }
    .tag {
        display: inline-block;
        padding: 0.38rem 0.75rem;
        margin: 0.7rem 0.35rem 0 0;
        border-radius: 999px;
        border: 1px solid rgba(88, 224, 229, 0.30);
        background: rgba(88, 224, 229, 0.07);
        color: #9af0f1;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .panel {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 19px;
        padding: 1.15rem 1.25rem;
    }
    .muted {
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.65;
    }
    .result-value {
        color: var(--cyan);
        font-size: clamp(2.4rem, 5vw, 3.5rem);
        font-weight: 800;
        line-height: 1.2;
        letter-spacing: -0.04em;
    }
    .result-unit {
        color: #c5d8e6;
        font-size: 1.1rem;
        font-weight: 600;
    }
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(100deg, #0faeb9, #347fe5);
        color: #fff;
        border: 0;
        border-radius: 13px;
        min-height: 3.1rem;
        font-weight: 800;
        width: 100%;
        box-shadow: 0 9px 24px rgba(20, 164, 202, 0.18);
        transition: filter 150ms ease, transform 150ms ease;
    }
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        color: #fff;
        border: 0;
        filter: brightness(1.09);
        transform: translateY(-1px);
    }
    [data-testid="stMetric"] {
        background: rgba(15, 31, 49, 0.88);
        padding: 1rem 1.1rem;
        border: 1px solid var(--border);
        border-radius: 16px;
    }
    [data-testid="stMetricLabel"] { color: #adc5d6 !important; }
    [data-testid="stMetricValue"] { color: #f5faff !important; }
    .footer {
        color: #829caf;
        font-size: 0.78rem;
        text-align: center;
        padding: 1.6rem 0 0.5rem;
    }
    .stNumberInput input {
        background: #10283a;
        color: #f4f9ff;
        border-radius: 10px;
    }
    [data-testid="stExpander"] {
        background: rgba(15, 31, 49, 0.65);
        border: 1px solid var(--border);
        border-radius: 14px;
    }
    hr { border-color: var(--border); }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- Load trained artifacts --------------------
@st.cache_resource(show_spinner="Loading the trained ANN model...")
def load_artifacts():
    """Load the trained ANN weights and the scaler statistics (plain NumPy)."""
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH.name}")
    with np.load(WEIGHTS_PATH) as data:
        params = {key: data[key] for key in data.files}
    if params["mean"].shape[0] != len(FEATURES):
        raise ValueError(
            f"The saved scaler expects {params['mean'].shape[0]} features, "
            f"but this app provides {len(FEATURES)}."
        )
    return params


def predict_power(values):
    """Standardize the inputs and run the 4-32-16-1 ReLU network."""
    p = load_artifacts()
    x = np.array([[values[name] for name in FEATURES]], dtype=np.float64)
    x = (x - p["mean"]) / p["scale"]
    x = np.maximum(x @ p["W0"] + p["b0"], 0.0)
    x = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    prediction = (x @ p["W2"] + p["b2"]).reshape(-1)

    if prediction.size == 0 or not np.isfinite(prediction[0]):
        raise ValueError("The model returned an invalid prediction.")

    return float(prediction[0])


# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("## ⚡ Power Plant AI")
    st.caption("Combined Cycle Power Plant · Regression")
    st.markdown("---")

    st.markdown("### 🧠 Model overview")
    st.markdown(
        """
        - **Algorithm:** Artificial Neural Network
        - **Architecture:** 4 → 32 → 16 → 1
        - **Hidden activation:** ReLU
        - **Prediction target:** Electrical output (MW)
        - **Preprocessing:** StandardScaler
        """
    )

    st.markdown("---")
    st.markdown("### 🚀 How to use")
    st.markdown(
        """
        1. Enter the four operating conditions.
        2. Select **Predict Power Output**.
        3. Review the estimate and input-range checks.
        """
    )
    st.caption(
        "Inputs outside the dataset's observed ranges are flagged because "
        "predictions may be less reliable."
    )


# -------------------- Hero section --------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-powered energy analytics</div>
        <div class="hero-title">
            Power Plant<br><span style="color:#58e0e5">Energy Predictor</span>
        </div>
        <div class="hero-sub">
            Estimate the electrical power output of a Combined Cycle Power Plant
            from its environmental operating conditions using a trained
            Artificial Neural Network.
        </div>
        <span class="tag">ANN Regression</span>
        <span class="tag">4 Input Features</span>
        <span class="tag">Instant Prediction</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------- Main layout --------------------
left, right = st.columns([1.12, 0.88], gap="large")

with left:
    st.markdown("### ⚙️ Operating conditions")
    st.markdown(
        '<div class="muted">Enter the environmental measurements used by the model.</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        col_a, col_b = st.columns(2)
        values = {}

        for index, feature in enumerate(FEATURES):
            info = FEATURE_INFO[feature]
            target_col = col_a if index % 2 == 0 else col_b

            with target_col:
                values[feature] = st.number_input(
                    f"{info['label']} ({info['unit']})",
                    min_value=float(info["min"] - 1000),
                    max_value=float(info["max"] + 1000),
                    value=float(info["default"]),
                    step=0.1,
                    format="%.2f",
                    help=(
                        f"{info['description']} "
                        f"Observed dataset range: {info['min']}–{info['max']} {info['unit']}."
                    ),
                )

        submitted = st.form_submit_button("⚡  Predict Power Output")

    st.markdown(
        '<div class="muted">Feature order is fixed to match model training: AT, V, AP, RH.</div>',
        unsafe_allow_html=True,
    )

with right:
    st.markdown("### 📊 Model performance")
    metric_cols = st.columns(2)
    metric_cols[0].metric("R² Score", MODEL_METRICS["R² Score"])
    metric_cols[1].metric("MAE", MODEL_METRICS["MAE"])

    metric_cols = st.columns(2)
    metric_cols[0].metric("RMSE", MODEL_METRICS["RMSE"])
    metric_cols[1].metric("MSE", MODEL_METRICS["MSE"])

    st.markdown(
        """
        <div class="panel">
            <div class="eyebrow">Held-out test set</div>
            <h3 style="margin:.45rem 0 .6rem">Model evaluation</h3>
            <div class="muted">
                These values are the evaluation metrics configured for this app.
                R² summarizes explained target variation, while MAE and RMSE
                describe prediction error in megawatts.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -------------------- Prediction result --------------------
if submitted:
    try:
        with st.spinner("Running the ANN prediction..."):
            prediction = predict_power(values)

        st.markdown("---")
        st.markdown("### ⚡ Prediction result")

        result_col, details_col = st.columns([1, 1], gap="large")

        with result_col:
            st.markdown(
                f"""
                <div class="panel">
                    <div class="eyebrow">Estimated power output</div>
                    <div class="result-value">{prediction:,.2f}
                        <span class="result-unit">MW</span>
                    </div>
                    <div class="muted">
                        Prediction generated by the trained ANN from the conditions entered above.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with details_col:
            st.markdown("**Input summary**")
            summary_df = pd.DataFrame(
                {
                    "Feature": FEATURES,
                    "Input value": [values[name] for name in FEATURES],
                    "Unit": [FEATURE_INFO[name]["unit"] for name in FEATURES],
                }
            )
            st.dataframe(
                summary_df,
                hide_index=True,
                use_container_width=True,
            )

        outside = [
            feature
            for feature in FEATURES
            if not (
                FEATURE_INFO[feature]["min"]
                <= values[feature]
                <= FEATURE_INFO[feature]["max"]
            )
        ]

        if outside:
            st.warning(
                "These inputs are outside the ranges observed in the training data: "
                f"{', '.join(outside)}. The model can still produce an estimate, "
                "but its reliability may be lower because this is extrapolation."
            )
        else:
            st.success(
                "All input values are within the feature ranges observed in the dataset."
            )

        with st.expander("View the prediction pipeline"):
            st.code(
                "Input values → DataFrame (AT, V, AP, RH) → "
                "Standardization → Trained ANN → Predicted PE",
                language="text",
            )

    except FileNotFoundError as exc:
        st.error(
            f"Required model artifact is missing: {exc}. "
            "Place power_plant_weights.npz "
            "in the same folder as app.py."
        )
    except (ValueError, TypeError) as exc:
        st.error(f"The prediction could not be completed: {exc}")
    except Exception as exc:
        st.error(
            "An unexpected error occurred while predicting. "
            "Check that the model and scaler were saved from the same training pipeline."
        )
        with st.expander("Technical details"):
            st.code(str(exc))


# -------------------- Project information --------------------
st.markdown("---")
with st.expander("ℹ️ About this project"):
    st.write(
        "This application uses the Combined Cycle Power Plant dataset. "
        "The ANN receives Ambient Temperature (AT), Exhaust Vacuum (V), "
        "Ambient Pressure (AP), and Relative Humidity (RH), then predicts "
        "Electrical Power Output (PE). This is a regression task."
    )
    st.write(
        "The configured network architecture is 4 input features → 32 neurons "
        "→ 16 neurons → 1 output neuron. The same StandardScaler fitted during "
        "training is applied to new inputs before prediction."
    )
    st.caption(
        f"Runtime: NumPy {np.__version__} · Streamlit {st.__version__}"
    )

st.markdown(
    '<div class="footer">Built with Python · NumPy · Streamlit</div>',
    unsafe_allow_html=True,
)
