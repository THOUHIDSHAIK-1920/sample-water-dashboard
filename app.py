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


# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------

st.set_page_config(
    page_title="Water Quality Monitoring System",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# CUSTOM DESIGN
# ---------------------------------------------------------

st.markdown(
    """
    <style>
        .main {
            background-color: #f5f9fc;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        .main-title {
            font-size: 42px;
            font-weight: 800;
            color: #073b5c;
            margin-bottom: 0;
        }

        .sub-title {
            font-size: 18px;
            color: #567080;
            margin-top: 4px;
            margin-bottom: 25px;
        }

        .result-safe {
            background: linear-gradient(
                135deg,
                #e8fff2,
                #c8f7dc
            );
            border-left: 8px solid #16a765;
            padding: 22px;
            border-radius: 12px;
            margin-top: 15px;
            margin-bottom: 15px;
        }

        .result-danger {
            background: linear-gradient(
                135deg,
                #fff0f0,
                #ffd7d7
            );
            border-left: 8px solid #d93025;
            padding: 22px;
            border-radius: 12px;
            margin-top: 15px;
            margin-bottom: 15px;
        }

        .result-heading {
            font-size: 27px;
            font-weight: 800;
            margin-bottom: 6px;
        }

        .result-text {
            font-size: 16px;
            margin-bottom: 0;
        }

        .info-card {.info-card p {
    color: #334e68 !important;
    font-size: 16px;
    line-height: 1.6;
}

.info-card h3 {
    color: #0b5d82 !important;
}

div[data-testid="stMetric"] label {
    color: #486581 !important;
}

div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #073b5c !important;
}

div[data-testid="stMetric"] {
    background-color: #ffffff !important;
}
        }

        .info-card h3 {
            color: #0b5d82;
            margin-top: 0;
        }

        .small-note {
            background-color: #fff8dd;
            border-left: 5px solid #e8a700;
            padding: 14px;
            border-radius: 8px;
            margin-top: 15px;
        }

        div[data-testid="stMetric"] {
            background-color: white;
            border: 1px solid #dbe7ee;
            padding: 15px;
            border-radius: 12px;
        }

        section[data-testid="stSidebar"] {
            background-color: #073b5c;
        }

        section[data-testid="stSidebar"] * {
            color: white;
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

    model_information = joblib.load(MODEL_PATH)

    return model_information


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
        "The trained model was not found. "
        "Run `python train_model.py` before opening the dashboard."
    )
    st.stop()


model = model_information["model"]
features = model_information["features"]
model_classes = list(model_information["classes"])


# ---------------------------------------------------------
# DISPLAY NAMES AND DEMONSTRATION LIMITS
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
    "pH": {
        "minimum": 6.5,
        "maximum": 8.5,
        "range": "6.5–8.5",
        "unit": "",
    },
    "Turbidity_NTU": {
        "minimum": 0,
        "maximum": 5,
        "range": "≤ 5 NTU",
        "unit": "NTU",
    },
    "TDS_mg_L": {
        "minimum": 0,
        "maximum": 500,
        "range": "≤ 500 mg/L",
        "unit": "mg/L",
    },
    "Temperature_C": {
        "minimum": 10,
        "maximum": 35,
        "range": "10–35 °C",
        "unit": "°C",
    },
    "Dissolved_Oxygen_mg_L": {
        "minimum": 5,
        "maximum": 12,
        "range": "≥ 5 mg/L",
        "unit": "mg/L",
    },
    "Conductivity_uS_cm": {
        "minimum": 0,
        "maximum": 1000,
        "range": "≤ 1000 µS/cm",
        "unit": "µS/cm",
    },
    "Nitrate_mg_L": {
        "minimum": 0,
        "maximum": 45,
        "range": "≤ 45 mg/L",
        "unit": "mg/L",
    },
    "Hardness_mg_L": {
        "minimum": 60,
        "maximum": 300,
        "range": "60–300 mg/L",
        "unit": "mg/L",
    },
    "Coliform_CFU_100mL": {
        "minimum": 0,
        "maximum": 0,
        "range": "0 CFU/100 mL",
        "unit": "CFU/100 mL",
    },
}


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def predict_water_quality(input_data):
    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    probability_map = {
        class_name: float(probability)
        for class_name, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    safe_probability = probability_map.get("Safe", 0.0)
    contaminated_probability = probability_map.get(
        "Contaminated",
        0.0,
    )

    return (
        prediction,
        safe_probability,
        contaminated_probability,
    )


def check_parameter_status(sample):
    records = []

    for feature in features:
        value = float(sample[feature])
        limit = DEMO_LIMITS[feature]

        minimum = limit["minimum"]
        maximum = limit["maximum"]

        if minimum <= value <= maximum:
            status = "✅ Normal"
        else:
            status = "⚠️ Warning"

        records.append(
            {
                "Parameter": DISPLAY_NAMES[feature],
                "Measured Value": round(value, 2),
                "Demonstration Range": limit["range"],
                "Status": status,
            }
        )

    return pd.DataFrame(records)


def calculate_compliance_score(status_table):
    normal_count = (
        status_table["Status"] == "✅ Normal"
    ).sum()

    total_parameters = len(status_table)

    return round(
        (normal_count / total_parameters) * 100,
        1,
    )


def create_probability_gauge(contamination_probability):
    percentage = contamination_probability * 100

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percentage,
            number={
                "suffix": "%",
                "font": {"size": 38},
            },
            title={
                "text": "Contamination Probability",
                "font": {"size": 18},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                },
                "bar": {
                    "color": "#d93025"
                    if percentage >= 50
                    else "#16a765"
                },
                "steps": [
                    {
                        "range": [0, 30],
                        "color": "#d8f5e5",
                    },
                    {
                        "range": [30, 60],
                        "color": "#fff2bf",
                    },
                    {
                        "range": [60, 100],
                        "color": "#ffd6d6",
                    },
                ],
                "threshold": {
                    "line": {
                        "color": "#222222",
                        "width": 4,
                    },
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )

    figure.update_layout(
        height=320,
        margin=dict(
            l=25,
            r=25,
            t=70,
            b=20,
        ),
    )

    return figure

def create_batch_template():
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
    st.markdown("# 💧 AquaSense AI")

    st.markdown(
        """
        Machine Learning-Based Water Quality Monitoring and
        Contamination Prediction
        """
    )

    st.divider()

    st.markdown("### System Status")

    st.success("Machine-learning model loaded")

    st.write("**Algorithm:** Random Forest")

    st.write(
        f"**Input parameters:** {len(features)}"
    )

    if metrics:
        sidebar_accuracy = (
            float(metrics.get("accuracy", 0)) * 100
        )

        st.write(
            f"**Model accuracy:** "
            f"{sidebar_accuracy:.2f}%"
        )

    st.divider()

    st.caption(
        "Academic demonstration system. "
        "Laboratory confirmation is required before making "
        "health or drinking-water decisions."
    )


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown(
    '<p class="main-title">💧 Water Quality Monitoring Dashboard</p>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <p class="sub-title">
        Analyse water parameters, predict contamination and
        generate clear safety alerts using Machine Learning.
    </p>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# TOP METRICS
# ---------------------------------------------------------

model_accuracy = (
    float(metrics.get("accuracy", 0)) * 100
    if metrics
    else 0
)

total_samples = (
    int(metrics.get("total_samples", len(dataset)))
    if metrics
    else len(dataset)
)

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

with metric_col1:
    st.metric(
        label="Model Accuracy",
        value=f"{model_accuracy:.2f}%",
    )

with metric_col2:
    st.metric(
        label="Dataset Samples",
        value=f"{total_samples:,}",
    )

with metric_col3:
    st.metric(
        label="Water Parameters",
        value=len(features),
    )

with metric_col4:
    st.metric(
        label="Prediction Classes",
        value="2",
        help="Safe and Contaminated",
    )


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
        "🔬 Manual Analysis",
        "📁 Batch CSV Prediction",
        "📊 Model Performance",
        "🗃️ Dataset",
    ]
)


# ---------------------------------------------------------
# OVERVIEW TAB
# ---------------------------------------------------------

with overview_tab:
    st.subheader("System Workflow")

    workflow_col1, workflow_col2, workflow_col3 = st.columns(3)

    with workflow_col1:
        st.markdown(
            """
            <div class="info-card">
                <h3>1. Data Collection</h3>
                <p>
                    Water-quality values are collected from
                    sensors, laboratory records or manual inputs.
                </p>
                <p>
                    Examples include pH, turbidity, TDS,
                    dissolved oxygen and nitrate.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with workflow_col2:
        st.markdown(
            """
            <div class="info-card">
                <h3>2. ML Analysis</h3>
                <p>
                    The trained Random Forest model studies all
                    nine water parameters together.
                </p>
                <p>
                    It identifies patterns associated with safe
                    and contaminated samples.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with workflow_col3:
        st.markdown(
            """
            <div class="info-card">
                <h3>3. Prediction and Alert</h3>
                <p>
                    The dashboard displays the predicted class,
                    confidence level and parameter warnings.
                </p>
                <p>
                    Results can also be downloaded for reporting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("System Architecture")

    st.markdown(
        """
        ```text
        Water Sensors / Laboratory Data / CSV File
                            ↓
                    Data Preprocessing
                            ↓
                Trained Random Forest Model
                            ↓
              Safe or Contaminated Prediction
                            ↓
            Dashboard, Charts, Warnings and Report
        ```
        """
    )

    st.markdown(
        """
        <div class="small-note">
            <strong>Important:</strong>
            The ranges used in this application match the
            educational dataset-generation rules. Actual water
            standards can differ by country, source and intended use.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# MANUAL PREDICTION TAB
# ---------------------------------------------------------

with manual_tab:
    st.subheader("Enter Water Sample Values")

    st.write(
        "Enter the measured water parameters and click "
        "**Analyse Water Quality**."
    )

    with st.form("manual_prediction_form"):
        input_col1, input_col2, input_col3 = st.columns(3)

        with input_col1:
            ph = st.number_input(
                "pH Level",
                min_value=0.0,
                max_value=14.0,
                value=7.2,
                step=0.1,
            )

            turbidity = st.number_input(
                "Turbidity (NTU)",
                min_value=0.0,
                max_value=100.0,
                value=2.0,
                step=0.1,
            )

            tds = st.number_input(
                "Total Dissolved Solids (mg/L)",
                min_value=0.0,
                max_value=5000.0,
                value=250.0,
                step=10.0,
            )

        with input_col2:
            temperature = st.number_input(
                "Temperature (°C)",
                min_value=0.0,
                max_value=60.0,
                value=25.0,
                step=0.5,
            )

            dissolved_oxygen = st.number_input(
                "Dissolved Oxygen (mg/L)",
                min_value=0.0,
                max_value=20.0,
                value=7.0,
                step=0.1,
            )

            conductivity = st.number_input(
                "Conductivity (µS/cm)",
                min_value=0.0,
                max_value=10000.0,
                value=500.0,
                step=10.0,
            )

        with input_col3:
            nitrate = st.number_input(
                "Nitrate (mg/L)",
                min_value=0.0,
                max_value=500.0,
                value=12.0,
                step=1.0,
            )

            hardness = st.number_input(
                "Hardness (mg/L)",
                min_value=0.0,
                max_value=1000.0,
                value=180.0,
                step=5.0,
            )

            coliform = st.number_input(
                "Coliform Bacteria (CFU/100 mL)",
                min_value=0,
                max_value=10000,
                value=0,
                step=1,
            )

        analyse_button = st.form_submit_button(
            "🔍 Analyse Water Quality",
            use_container_width=True,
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

        input_dataframe = pd.DataFrame(
            [sample_values],
            columns=features,
        )

        (
            prediction,
            safe_probability,
            contaminated_probability,
        ) = predict_water_quality(input_dataframe)

        parameter_status = check_parameter_status(
            sample_values
        )

        compliance_score = calculate_compliance_score(
            parameter_status
        )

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
        contaminated_probability = result[
            "contaminated_probability"
        ]
        parameter_status = result["parameter_status"]
        compliance_score = result["compliance_score"]
        input_dataframe = result["input_dataframe"]

        if prediction == "Safe":
            st.markdown(
                f"""
                <div class="result-safe">
                    <div class="result-heading">
                        ✅ Water Quality Prediction: SAFE
                    </div>
                    <p class="result-text">
                        The model predicts that this sample is
                        safe with {safe_probability * 100:.2f}%
                        probability.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-danger">
                    <div class="result-heading">
                        ⚠️ Water Quality Prediction: CONTAMINATED
                    </div>
                    <p class="result-text">
                        The model detected possible contamination
                        with {contaminated_probability * 100:.2f}%
                        probability.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric(
                "Safe Probability",
                f"{safe_probability * 100:.2f}%",
            )

        with result_col2:
            st.metric(
                "Contamination Probability",
                f"{contaminated_probability * 100:.2f}%",
            )

        with result_col3:
            st.metric(
                "Parameter Compliance Score",
                f"{compliance_score:.1f}%",
            )

        chart_col, status_col = st.columns(
            [1, 1.3]
        )

        with chart_col:
            gauge = create_probability_gauge(
                contaminated_probability
            )

            st.plotly_chart(
                gauge,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        with status_col:
            st.markdown("### Parameter Status")

            st.dataframe(
                parameter_status,
                use_container_width=True,
                hide_index=True,
            )

        warning_rows = parameter_status[
            parameter_status["Status"] == "⚠️ Warning"
        ]

        if len(warning_rows) > 0:
            warning_parameters = ", ".join(
                warning_rows["Parameter"].tolist()
            )

            st.warning(
                "Parameters requiring attention: "
                f"{warning_parameters}"
            )
        else:
            st.success(
                "All entered parameters are within the "
                "demonstration ranges."
            )

        report_data = input_dataframe.copy()

        report_data["Predicted_Quality"] = prediction

        report_data["Safe_Probability_Percent"] = round(
            safe_probability * 100,
            2,
        )

        report_data[
            "Contamination_Probability_Percent"
        ] = round(
            contaminated_probability * 100,
            2,
        )

        report_data[
            "Parameter_Compliance_Score"
        ] = compliance_score

        st.download_button(
            label="⬇️ Download Prediction Report",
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

    st.write(
        "Upload a CSV file containing the nine required "
        "water-quality columns."
    )

    template = create_batch_template()

    st.download_button(
        label="⬇️ Download CSV Template",
        data=template.to_csv(index=False),
        file_name="water_quality_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload Water Quality CSV",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)

            st.markdown("### Uploaded Data")

            st.dataframe(
                uploaded_data.head(20),
                use_container_width=True,
                hide_index=True,
            )

            missing_columns = [
                column
                for column in features
                if column not in uploaded_data.columns
            ]

            if missing_columns:
                st.error(
                    "The uploaded file is missing these columns: "
                    + ", ".join(missing_columns)
                )
            else:
                batch_inputs = uploaded_data[
                    features
                ].copy()

                for column in features:
                    batch_inputs[column] = pd.to_numeric(
                        batch_inputs[column],
                        errors="coerce",
                    )

                invalid_rows = batch_inputs.isna().any(
                    axis=1
                )

                if invalid_rows.any():
                    st.error(
                        "Some rows contain missing or non-numeric "
                        "values. Correct them and upload the file again."
                    )
                else:
                    batch_predictions = model.predict(
                        batch_inputs
                    )

                    batch_probabilities = (
                        model.predict_proba(batch_inputs)
                    )

                    contaminated_index = (
                        model_classes.index("Contaminated")
                    )

                    safe_index = model_classes.index("Safe")

                    results = uploaded_data.copy()

                    results["Predicted_Quality"] = (
                        batch_predictions
                    )

                    results["Safe_Probability_Percent"] = (
                        batch_probabilities[:, safe_index]
                        * 100
                    ).round(2)

                    results[
                        "Contamination_Probability_Percent"
                    ] = (
                        batch_probabilities[
                            :,
                            contaminated_index,
                        ]
                        * 100
                    ).round(2)

                    safe_count = (
                        results["Predicted_Quality"] == "Safe"
                    ).sum()

                    contaminated_count = (
                        results["Predicted_Quality"]
                        == "Contaminated"
                    ).sum()

                    batch_col1, batch_col2, batch_col3 = (
                        st.columns(3)
                    )

                    with batch_col1:
                        st.metric(
                            "Total Samples",
                            len(results),
                        )

                    with batch_col2:
                        st.metric(
                            "Safe Samples",
                            int(safe_count),
                        )

                    with batch_col3:
                        st.metric(
                            "Contaminated Samples",
                            int(contaminated_count),
                        )

                    result_counts = (
                        results["Predicted_Quality"]
                        .value_counts()
                        .reset_index()
                    )

                    result_counts.columns = [
                        "Water Quality",
                        "Number of Samples",
                    ]

                    batch_chart = px.bar(
                        result_counts,
                        x="Water Quality",
                        y="Number of Samples",
                        text="Number of Samples",
                        title="Batch Prediction Summary",
                    )

                    batch_chart.update_layout(
                        showlegend=False
                    )

                    st.plotly_chart(
                        batch_chart,
                        use_container_width=True,
                    )

                    st.markdown("### Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.download_button(
                        label="⬇️ Download All Results",
                        data=results.to_csv(index=False),
                        file_name=(
                            "batch_water_quality_predictions.csv"
                        ),
                        mime="text/csv",
                        use_container_width=True,
                    )

        except Exception as error:
            st.error(
                f"Unable to process the uploaded file: {error}"
            )


# ---------------------------------------------------------
# MODEL PERFORMANCE TAB
# ---------------------------------------------------------

with performance_tab:
    st.subheader("Machine-Learning Model Performance")

    performance_col1, performance_col2, performance_col3 = (
        st.columns(3)
    )

    with performance_col1:
        st.metric(
            "Testing Accuracy",
            f"{model_accuracy:.2f}%",
        )

    with performance_col2:
        st.metric(
            "Training Samples",
            f"{metrics.get('training_samples', 0):,}",
        )

    with performance_col3:
        st.metric(
            "Testing Samples",
            f"{metrics.get('testing_samples', 0):,}",
        )

    st.markdown("### Confusion Matrix")

    confusion_values = metrics.get(
        "confusion_matrix",
        [],
    )

    if confusion_values:
        confusion_dataframe = pd.DataFrame(
            confusion_values,
            index=[
                "Actual Safe",
                "Actual Contaminated",
            ],
            columns=[
                "Predicted Safe",
                "Predicted Contaminated",
            ],
        )

        st.dataframe(
            confusion_dataframe,
            use_container_width=True,
        )

    if not feature_importance.empty:
        st.markdown("### Feature Importance")

        importance_chart = px.bar(
            feature_importance.sort_values(
                by="Importance",
                ascending=True,
            ),
            x="Importance",
            y="Feature",
            orientation="h",
            title=(
                "Influence of Each Parameter on Model Predictions"
            ),
        )

        importance_chart.update_layout(
            height=500,
            yaxis_title="Water Parameter",
            xaxis_title="Importance Score",
        )

        st.plotly_chart(
            importance_chart,
            use_container_width=True,
        )

    st.info(
        "Random Forest combines predictions from multiple "
        "decision trees. The final class is obtained from the "
        "combined tree predictions."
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
            st.metric(
                "Number of Rows",
                f"{len(dataset):,}",
            )

        with dataset_col2:
            st.metric(
                "Number of Columns",
                len(dataset.columns),
            )

        class_counts = (
            dataset["Water_Quality"]
            .value_counts()
            .reset_index()
        )

        class_counts.columns = [
            "Water Quality",
            "Samples",
        ]

        distribution_chart = px.pie(
            class_counts,
            names="Water Quality",
            values="Samples",
            title="Dataset Class Distribution",
            hole=0.45,
        )

        st.plotly_chart(
            distribution_chart,
            use_container_width=True,
        )

        st.markdown("### Dataset Preview")

        st.dataframe(
            dataset.head(100),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="⬇️ Download Complete Dataset",
            data=dataset.to_csv(index=False),
            file_name="water_quality_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.caption(
            "This dataset was synthetically generated for an "
            "academic machine-learning demonstration."
        )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "AquaSense AI | Machine Learning-Based Water Quality "
    "Monitoring and Contamination Prediction"
)