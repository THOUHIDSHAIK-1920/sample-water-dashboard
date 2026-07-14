from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# FILE LOCATIONS
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "water_quality_model.pkl"
DATASET_PATH = BASE_DIR / "water_quality.csv"
METRICS_PATH = BASE_DIR / "model_metrics.json"
IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"
SIDEBAR_IMAGE_PATH = BASE_DIR / "sidebar_water.png"
HERO_IMAGE_PATH = BASE_DIR / "hero_water.jpg"


# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------

st.set_page_config(
    page_title="AquaSense AI",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# SAFE MODERN DESIGN (CSS ONLY)
# ---------------------------------------------------------

st.markdown(
    """
<style>
:root {
    --navy: #063b5a;
    --blue: #087ca5;
    --cyan: #0891b2;
    --light: #f4fbff;
    --border: #d7e8f1;
    --text: #16364a;
    --muted: #5f7686;
}

html, body, [class*="css"] {
    font-family: "Segoe UI", Arial, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 92% 3%, rgba(56,189,248,.15), transparent 26%),
        linear-gradient(180deg, #f7fcff 0%, #edf7fc 100%);
}

.block-container {
    max-width: 1480px;
    padding-top: 1.25rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #073b5c 0%, #075985 55%, #0369a1 100%);
    border-right: 1px solid rgba(255,255,255,.15);
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

section[data-testid="stSidebar"] img {
    border-radius: 20px;
    box-shadow: 0 14px 32px rgba(0,0,0,.22);
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.2);
}

section[data-testid="stSidebar"] div[data-testid="stAlert"] {
    background: rgba(15, 150, 130, .32);
    border: 1px solid rgba(103, 232, 249, .25);
    border-radius: 14px;
}

/* Hero */
.st-key-hero {
    background: linear-gradient(125deg, #063b5a 0%, #075985 52%, #0891b2 100%);
    border: 0 !important;
    border-radius: 24px !important;
    padding: 22px 26px !important;
    box-shadow: 0 18px 46px rgba(3,105,161,.22);
    overflow: hidden;
}

.st-key-hero h1,
.st-key-hero h2,
.st-key-hero h3,
.st-key-hero p,
.st-key-hero span,
.st-key-hero label {
    color: #ffffff !important;
}

.st-key-hero img {
    border-radius: 18px;
    width: 100%;
    min-height: 210px;
    object-fit: cover;
}

.st-key-hero-badge {
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.22) !important;
    border-radius: 12px !important;
    padding: 8px 10px !important;
    text-align: center;
}

.st-key-hero-badge p {
    margin: 0;
    color: #ffffff !important;
    font-size: .88rem;
    font-weight: 650;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,.96);
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0 9px 27px rgba(7,89,133,.08);
    transition: transform .2s ease, box-shadow .2s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 15px 34px rgba(7,89,133,.14);
}

div[data-testid="stMetric"] label {
    color: var(--muted) !important;
    font-size: .88rem !important;
    font-weight: 650 !important;
}

div[data-testid="stMetricValue"] {
    color: var(--navy) !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
}

/* Tabs */
div[data-baseweb="tab-list"] {
    gap: 7px;
    padding: 7px;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 6px 20px rgba(7,89,133,.06);
}

button[data-baseweb="tab"] {
    height: 46px;
    border-radius: 9px;
    padding-left: 16px;
    padding-right: 16px;
    color: #405f72;
    font-weight: 650;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #087ca5, #0891b2);
    color: #ffffff !important;
}

/* Headings */
h1, h2, h3 {
    color: var(--navy);
    letter-spacing: -.02em;
}

/* Generic bordered cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--border) !important;
    border-radius: 18px !important;
    background: rgba(255,255,255,.94);
    box-shadow: 0 9px 26px rgba(7,89,133,.07);
}

.st-key-workflow-1,
.st-key-workflow-2,
.st-key-workflow-3 {
    min-height: 250px;
}

.st-key-workflow-1 { border-top: 5px solid #2584e8 !important; }
.st-key-workflow-2 { border-top: 5px solid #24a35a !important; }
.st-key-workflow-3 { border-top: 5px solid #7454e8 !important; }

.st-key-architecture {
    border-top: 5px solid #0891b2 !important;
}

/* Architecture steps */
.st-key-arch-step {
    background: #eef8fd;
    border: 1px solid #b9e0f1 !important;
    border-radius: 11px !important;
    box-shadow: none !important;
    text-align: center;
    padding: 6px 10px !important;
}

/* Inputs */
div[data-baseweb="input"] {
    background: #ffffff;
    border-radius: 11px;
    border-color: #cbdfe9;
}

div[data-baseweb="input"]:focus-within {
    border-color: #0891b2;
    box-shadow: 0 0 0 3px rgba(8,145,178,.12);
}

/* Buttons */
div[data-testid="stButton"] > button,
div[data-testid="stFormSubmitButton"] > button,
div[data-testid="stDownloadButton"] > button {
    min-height: 47px;
    border: none;
    border-radius: 11px;
    background: linear-gradient(135deg, #087ca5, #0891b2);
    color: #ffffff;
    font-weight: 750;
    box-shadow: 0 7px 18px rgba(8,145,178,.20);
}

div[data-testid="stButton"] > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover,
div[data-testid="stDownloadButton"] > button:hover {
    color: #ffffff;
    transform: translateY(-2px);
}

/* File uploader */
section[data-testid="stFileUploaderDropzone"] {
    background: #f5fbfe;
    border: 2px dashed #86c6dc;
    border-radius: 15px;
}

/* Tables */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 7px 20px rgba(7,89,133,.06);
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 14px;
}

/* Footer */
.app-footer {
    color: #6c8391;
    text-align: center;
    padding: 8px 0 4px;
}

@media screen and (max-width: 850px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    button[data-baseweb="tab"] {
        font-size: .76rem;
        padding-left: 8px;
        padding-right: 8px;
    }
}
</style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# LOAD PROJECT FILES
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATASET_PATH)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_feature_importance():
    if not IMPORTANCE_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(IMPORTANCE_PATH)


model_information = load_model()
dataset = load_dataset()
metrics = load_metrics()
feature_importance = load_feature_importance()

if model_information is None:
    st.error(
        "The trained model was not found. Run `python train_model.py` "
        "before opening the dashboard."
    )
    st.stop()

model = model_information["model"]
features = model_information["features"]
model_classes = list(model_information["classes"])


# ---------------------------------------------------------
# LABELS AND EDUCATIONAL RANGES
# ---------------------------------------------------------

DISPLAY_NAMES = {
    "pH": "pH Level",
    "Turbidity_NTU": "Turbidity",
    "TDS_mg_L": "Total Dissolved Solids",
    "Temperature_C": "Temperature",
    "Dissolved_Oxygen_mg_L": "Dissolved Oxygen",
    "Conductivity_uS_cm": "Conductivity",
    "Nitrate_mg_L": "Nitrate",
    "Hardness_mg_L": "Hardness",
    "Coliform_CFU_100mL": "Coliform Bacteria",
}

DEMO_LIMITS = {
    "pH": {"minimum": 6.5, "maximum": 8.5, "range": "6.5–8.5"},
    "Turbidity_NTU": {"minimum": 0, "maximum": 5, "range": "≤ 5 NTU"},
    "TDS_mg_L": {"minimum": 0, "maximum": 500, "range": "≤ 500 mg/L"},
    "Temperature_C": {"minimum": 10, "maximum": 35, "range": "10–35 °C"},
    "Dissolved_Oxygen_mg_L": {"minimum": 5, "maximum": 12, "range": "≥ 5 mg/L"},
    "Conductivity_uS_cm": {"minimum": 0, "maximum": 1000, "range": "≤ 1000 µS/cm"},
    "Nitrate_mg_L": {"minimum": 0, "maximum": 45, "range": "≤ 45 mg/L"},
    "Hardness_mg_L": {"minimum": 60, "maximum": 300, "range": "60–300 mg/L"},
    "Coliform_CFU_100mL": {"minimum": 0, "maximum": 0, "range": "0 CFU/100 mL"},
}


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def predict_water_quality(input_data: pd.DataFrame):
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    probability_map = {
        class_name: float(probability)
        for class_name, probability in zip(model.classes_, probabilities)
    }
    return (
        prediction,
        probability_map.get("Safe", 0.0),
        probability_map.get("Contaminated", 0.0),
    )


def check_parameter_status(sample: dict) -> pd.DataFrame:
    records = []
    for feature in features:
        value = float(sample[feature])
        limit = DEMO_LIMITS[feature]
        status = (
            "✅ Normal"
            if limit["minimum"] <= value <= limit["maximum"]
            else "⚠️ Warning"
        )
        records.append(
            {
                "Parameter": DISPLAY_NAMES[feature],
                "Measured Value": round(value, 2),
                "Demonstration Range": limit["range"],
                "Status": status,
            }
        )
    return pd.DataFrame(records)


def calculate_compliance_score(status_table: pd.DataFrame) -> float:
    normal_count = (status_table["Status"] == "✅ Normal").sum()
    return round((normal_count / len(status_table)) * 100, 1)


def create_probability_gauge(contamination_probability: float):
    percentage = contamination_probability * 100
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percentage,
            number={"suffix": "%", "font": {"size": 38}},
            title={"text": "Contamination Probability", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#d93025" if percentage >= 50 else "#16a765"},
                "steps": [
                    {"range": [0, 30], "color": "#d8f5e5"},
                    {"range": [30, 60], "color": "#fff2bf"},
                    {"range": [60, 100], "color": "#ffd6d6"},
                ],
                "threshold": {
                    "line": {"color": "#222222", "width": 4},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    figure.update_layout(height=320, margin=dict(l=25, r=25, t=70, b=20))
    return figure


def create_batch_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pH": 7.2,
                "Turbidity_NTU": 2.0,
                "TDS_mg_L": 250,
                "Temperature_C": 25,
                "Dissolved_Oxygen_mg_L": 7.0,
                "Conductivity_uS_cm": 500,
                "Nitrate_mg_L": 12,
                "Hardness_mg_L": 180,
                "Coliform_CFU_100mL": 0,
            },
            {
                "pH": 5.4,
                "Turbidity_NTU": 13,
                "TDS_mg_L": 900,
                "Temperature_C": 38,
                "Dissolved_Oxygen_mg_L": 3.2,
                "Conductivity_uS_cm": 1700,
                "Nitrate_mg_L": 70,
                "Hardness_mg_L": 420,
                "Coliform_CFU_100mL": 90,
            },
        ]
    )


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    if SIDEBAR_IMAGE_PATH.exists():
        st.image(str(SIDEBAR_IMAGE_PATH), use_container_width=True)

    st.markdown("# AquaSense AI")
    st.caption("SMART WATER INTELLIGENCE")
    st.info(
        "Machine Learning-Based Water Quality Monitoring and "
        "Contamination Prediction"
    )

    st.divider()
    st.markdown("### System Status")
    st.success("Machine-learning model loaded")
    st.write("**Algorithm:** Random Forest")
    st.write(f"**Input parameters:** {len(features)}")

    if metrics:
        sidebar_accuracy = float(metrics.get("accuracy", 0)) * 100
        st.write(f"**Model accuracy:** {sidebar_accuracy:.2f}%")

    st.divider()
    st.caption(
        "Academic demonstration system. Laboratory confirmation is required "
        "before making health or drinking-water decisions."
    )


# ---------------------------------------------------------
# HERO
# ---------------------------------------------------------

with st.container(key="hero", border=True):
    hero_left, hero_right = st.columns([1.35, 1], vertical_alignment="center")

    with hero_left:
        st.caption("🌊 INTELLIGENT ENVIRONMENTAL MONITORING")
        st.title("AquaSense AI")
        st.markdown(
            "### Machine Learning-Based Water Quality Monitoring and "
            "Contamination Prediction"
        )
        st.write(
            "Analyse water parameters, predict contamination and generate "
            "clear safety alerts using a trained Random Forest model."
        )

        badge_columns = st.columns(4)
        badge_texts = [
            "🤖 Machine Learning",
            "💧 9 Parameters",
            "📊 Real-Time Prediction",
            "📁 CSV Batch Analysis",
        ]
        for badge_index, (column, badge) in enumerate(
            zip(badge_columns, badge_texts),
            start=1,
        ):
            with column:
                with st.container(
                    key=f"hero-badge-{badge_index}",
                    border=True,
                ):
                    st.markdown(f"**{badge}**")

    with hero_right:
        if HERO_IMAGE_PATH.exists():
            st.image(str(HERO_IMAGE_PATH), use_container_width=True)


# ---------------------------------------------------------
# TOP METRICS
# ---------------------------------------------------------

model_accuracy = float(metrics.get("accuracy", 0)) * 100 if metrics else 0
sample_count = int(metrics.get("total_samples", len(dataset))) if metrics else len(dataset)

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
with metric_col1:
    st.metric("🎯 Model Accuracy", f"{model_accuracy:.2f}%")
with metric_col2:
    st.metric("🗃️ Dataset Samples", f"{sample_count:,}")
with metric_col3:
    st.metric("💧 Water Parameters", len(features))
with metric_col4:
    st.metric("🛡️ Prediction Classes", 2, help="Safe and Contaminated")


# ---------------------------------------------------------
# MAIN TABS
# ---------------------------------------------------------

(
    overview_tab,
    manual_tab,
    batch_tab,
    performance_tab,
    dataset_tab,
) = st.tabs(
    [
        "🏠 Overview",
        "🧪 Manual Analysis",
        "📁 Batch CSV Prediction",
        "📊 Model Performance",
        "🗃️ Dataset",
    ]
)


# ---------------------------------------------------------
# OVERVIEW TAB
# ---------------------------------------------------------

with overview_tab:
    workflow_area, architecture_area = st.columns([1.7, 1])

    with workflow_area:
        st.subheader("System Workflow")
        card1, card2, card3 = st.columns(3)

        with card1:
            with st.container(key="workflow-1", border=True):
                st.markdown("### ① 🧪 Data Collection")
                st.write(
                    "Water-quality values are collected from sensors, "
                    "laboratory records or manual inputs."
                )
                st.caption("Examples: pH, turbidity, TDS, dissolved oxygen and nitrate.")

        with card2:
            with st.container(key="workflow-2", border=True):
                st.markdown("### ② 🧠 ML Analysis")
                st.write(
                    "The trained Random Forest model studies all nine water "
                    "parameters together."
                )
                st.caption("It identifies patterns associated with safe and contaminated samples.")

        with card3:
            with st.container(key="workflow-3", border=True):
                st.markdown("### ③ 🛡️ Prediction & Alert")
                st.write(
                    "The dashboard displays the predicted class, confidence "
                    "level and parameter warnings."
                )
                st.caption("Results can also be downloaded for reporting.")

    with architecture_area:
        st.subheader("System Architecture")
        with st.container(key="architecture", border=True):
            architecture_steps = [
                "💧 Water Sensors / Laboratory Data / CSV File",
                "⚙️ Data Preprocessing",
                "🧠 Trained Random Forest Model",
                "🛡️ Safe or Contaminated Prediction",
                "📊 Dashboard, Charts, Warnings and Report",
            ]
            for index, step in enumerate(architecture_steps):
                with st.container(
                    key=f"arch-step-{index}",
                    border=True,
                ):
                    st.markdown(f"**{step}**")
                if index < len(architecture_steps) - 1:
                    st.markdown("<div style='text-align:center;font-size:24px;color:#087ca5;'>↓</div>", unsafe_allow_html=True)

    st.warning(
        "**Important:** The ranges used in this application match the "
        "educational dataset-generation rules. Actual water standards can "
        "differ by country, source and intended use."
    )


# ---------------------------------------------------------
# MANUAL PREDICTION TAB
# ---------------------------------------------------------

with manual_tab:
    st.subheader("Manual Water Sample Analysis")
    st.write("Enter the measured values and click **Analyse Water Quality**.")

    with st.form("manual_prediction_form"):
        input_col1, input_col2, input_col3 = st.columns(3)

        with input_col1:
            ph = st.number_input("pH Level", 0.0, 14.0, 7.2, 0.1)
            turbidity = st.number_input("Turbidity (NTU)", 0.0, 100.0, 2.0, 0.1)
            tds = st.number_input("Total Dissolved Solids (mg/L)", 0.0, 5000.0, 250.0, 10.0)

        with input_col2:
            temperature = st.number_input("Temperature (°C)", 0.0, 60.0, 25.0, 0.5)
            dissolved_oxygen = st.number_input("Dissolved Oxygen (mg/L)", 0.0, 20.0, 7.0, 0.1)
            conductivity = st.number_input("Conductivity (µS/cm)", 0.0, 10000.0, 500.0, 10.0)

        with input_col3:
            nitrate = st.number_input("Nitrate (mg/L)", 0.0, 500.0, 12.0, 1.0)
            hardness = st.number_input("Hardness (mg/L)", 0.0, 1000.0, 180.0, 5.0)
            coliform = st.number_input("Coliform Bacteria (CFU/100 mL)", 0, 10000, 0, 1)

        analyse_button = st.form_submit_button(
            "🔍 Analyse Water Quality", use_container_width=True
        )

    if analyse_button:
        sample_values = {
            "pH": ph,
            "Turbidity_NTU": turbidity,
            "TDS_mg_L": tds,
            "Temperature_C": temperature,
            "Dissolved_Oxygen_mg_L": dissolved_oxygen,
            "Conductivity_uS_cm": conductivity,
            "Nitrate_mg_L": nitrate,
            "Hardness_mg_L": hardness,
            "Coliform_CFU_100mL": coliform,
        }
        input_dataframe = pd.DataFrame([sample_values], columns=features)
        prediction, safe_probability, contaminated_probability = predict_water_quality(
            input_dataframe
        )
        parameter_status = check_parameter_status(sample_values)
        compliance_score = calculate_compliance_score(parameter_status)
        st.session_state["manual_prediction"] = {
            "prediction": prediction,
            "safe_probability": safe_probability,
            "contaminated_probability": contaminated_probability,
            "parameter_status": parameter_status,
            "compliance_score": compliance_score,
            "input_dataframe": input_dataframe,
        }

    if "manual_prediction" in st.session_state:
        result = st.session_state["manual_prediction"]
        prediction = result["prediction"]
        safe_probability = result["safe_probability"]
        contaminated_probability = result["contaminated_probability"]
        parameter_status = result["parameter_status"]
        compliance_score = result["compliance_score"]
        input_dataframe = result["input_dataframe"]

        if prediction == "Safe":
            st.success(
                f"### ✅ Water Quality Prediction: SAFE\n"
                f"The model predicts this sample is safe with "
                f"**{safe_probability * 100:.2f}% probability**."
            )
        else:
            st.error(
                f"### ⚠️ Water Quality Prediction: CONTAMINATED\n"
                f"Possible contamination was detected with "
                f"**{contaminated_probability * 100:.2f}% probability**."
            )

        result_col1, result_col2, result_col3 = st.columns(3)
        with result_col1:
            st.metric("Safe Probability", f"{safe_probability * 100:.2f}%")
        with result_col2:
            st.metric("Contamination Probability", f"{contaminated_probability * 100:.2f}%")
        with result_col3:
            st.metric("Parameter Compliance Score", f"{compliance_score:.1f}%")

        chart_col, status_col = st.columns([1, 1.35])
        with chart_col:
            st.plotly_chart(
                create_probability_gauge(contaminated_probability),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with status_col:
            st.markdown("### Parameter Status")
            st.dataframe(parameter_status, use_container_width=True, hide_index=True)

        warning_rows = parameter_status[parameter_status["Status"] == "⚠️ Warning"]
        if len(warning_rows):
            st.warning(
                "Parameters requiring attention: "
                + ", ".join(warning_rows["Parameter"].tolist())
            )
        else:
            st.success("All entered parameters are within the demonstration ranges.")

        report_data = input_dataframe.copy()
        report_data["Predicted_Quality"] = prediction
        report_data["Safe_Probability_Percent"] = round(safe_probability * 100, 2)
        report_data["Contamination_Probability_Percent"] = round(
            contaminated_probability * 100, 2
        )
        report_data["Parameter_Compliance_Score"] = compliance_score

        st.download_button(
            "⬇️ Download Prediction Report",
            data=report_data.to_csv(index=False),
            file_name="water_quality_prediction.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------
# BATCH CSV TAB
# ---------------------------------------------------------

with batch_tab:
    st.subheader("Predict Multiple Water Samples")
    st.write("Upload a CSV file containing the nine required water-quality columns.")

    template = create_batch_template()
    st.download_button(
        "⬇️ Download CSV Template",
        data=template.to_csv(index=False),
        file_name="water_quality_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Water Quality CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
            st.markdown("### Uploaded Data")
            st.dataframe(uploaded_data.head(20), use_container_width=True, hide_index=True)

            missing_columns = [column for column in features if column not in uploaded_data.columns]
            if missing_columns:
                st.error("Missing columns: " + ", ".join(missing_columns))
            else:
                batch_inputs = uploaded_data[features].copy()
                for column in features:
                    batch_inputs[column] = pd.to_numeric(batch_inputs[column], errors="coerce")

                if batch_inputs.isna().any(axis=1).any():
                    st.error("Some rows contain missing or non-numeric values.")
                else:
                    batch_predictions = model.predict(batch_inputs)
                    batch_probabilities = model.predict_proba(batch_inputs)
                    contaminated_index = model_classes.index("Contaminated")
                    safe_index = model_classes.index("Safe")

                    results = uploaded_data.copy()
                    results["Predicted_Quality"] = batch_predictions
                    results["Safe_Probability_Percent"] = (
                        batch_probabilities[:, safe_index] * 100
                    ).round(2)
                    results["Contamination_Probability_Percent"] = (
                        batch_probabilities[:, contaminated_index] * 100
                    ).round(2)

                    safe_count = (results["Predicted_Quality"] == "Safe").sum()
                    contaminated_count = (
                        results["Predicted_Quality"] == "Contaminated"
                    ).sum()

                    batch_col1, batch_col2, batch_col3 = st.columns(3)
                    with batch_col1:
                        st.metric("Total Samples", len(results))
                    with batch_col2:
                        st.metric("Safe Samples", int(safe_count))
                    with batch_col3:
                        st.metric("Contaminated Samples", int(contaminated_count))

                    result_counts = results["Predicted_Quality"].value_counts().reset_index()
                    result_counts.columns = ["Water Quality", "Number of Samples"]
                    batch_chart = px.bar(
                        result_counts,
                        x="Water Quality",
                        y="Number of Samples",
                        text="Number of Samples",
                        title="Batch Prediction Summary",
                    )
                    batch_chart.update_layout(showlegend=False)
                    st.plotly_chart(batch_chart, use_container_width=True)

                    st.markdown("### Prediction Results")
                    st.dataframe(results, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇️ Download All Results",
                        data=results.to_csv(index=False),
                        file_name="batch_water_quality_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
        except Exception as error:
            st.error(f"Unable to process the uploaded file: {error}")


# ---------------------------------------------------------
# MODEL PERFORMANCE TAB
# ---------------------------------------------------------

with performance_tab:
    st.subheader("Machine-Learning Model Performance")
    performance_col1, performance_col2, performance_col3 = st.columns(3)
    with performance_col1:
        st.metric("Testing Accuracy", f"{model_accuracy:.2f}%")
    with performance_col2:
        st.metric("Training Samples", f"{metrics.get('training_samples', 0):,}")
    with performance_col3:
        st.metric("Testing Samples", f"{metrics.get('testing_samples', 0):,}")

    st.markdown("### Confusion Matrix")
    confusion_values = metrics.get("confusion_matrix", [])
    if confusion_values:
        confusion_dataframe = pd.DataFrame(
            confusion_values,
            index=["Actual Safe", "Actual Contaminated"],
            columns=["Predicted Safe", "Predicted Contaminated"],
        )
        st.dataframe(confusion_dataframe, use_container_width=True)

    if not feature_importance.empty:
        st.markdown("### Feature Importance")
        importance_chart = px.bar(
            feature_importance.sort_values("Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Influence of Each Parameter on Model Predictions",
        )
        importance_chart.update_layout(height=500)
        st.plotly_chart(importance_chart, use_container_width=True)

    st.info(
        "Random Forest combines predictions from multiple decision trees. "
        "The final class is obtained from their combined predictions."
    )


# ---------------------------------------------------------
# DATASET TAB
# ---------------------------------------------------------

with dataset_tab:
    st.subheader("Water Quality Dataset")
    if dataset.empty:
        st.warning("Dataset file was not found.")
    else:
        dataset_col1, dataset_col2 = st.columns(2)
        with dataset_col1:
            st.metric("Number of Rows", f"{len(dataset):,}")
        with dataset_col2:
            st.metric("Number of Columns", len(dataset.columns))

        class_counts = dataset["Water_Quality"].value_counts().reset_index()
        class_counts.columns = ["Water Quality", "Samples"]
        distribution_chart = px.pie(
            class_counts,
            names="Water Quality",
            values="Samples",
            title="Dataset Class Distribution",
            hole=0.45,
        )
        st.plotly_chart(distribution_chart, use_container_width=True)

        st.markdown("### Dataset Preview")
        st.dataframe(dataset.head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Complete Dataset",
            data=dataset.to_csv(index=False),
            file_name="water_quality_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(
            "This dataset was synthetically generated for an academic "
            "machine-learning demonstration."
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()
st.markdown(
    "<div class='app-footer'>💧 AquaSense AI | Machine Learning-Based Water "
    "Quality Monitoring and Contamination Prediction</div>",
    unsafe_allow_html=True,
)
