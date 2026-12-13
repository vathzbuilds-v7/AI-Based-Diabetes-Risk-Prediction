import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix
)

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

h1, h2, h3 {
    color: #f1f5f9;
}

.metric-card {
    background: #172438;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263b54;
    text-align: center;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #2dd4bf;
    font-size: 26px;
    font-weight: bold;
}

.result-card {
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    margin-bottom: 15px;
}

.low-risk {
    background: #12372c;
    border: 1px solid #22c55e;
}

.medium-risk {
    background: #42351b;
    border: 1px solid #eab308;
}

.high-risk {
    background: #451f29;
    border: 1px solid #ef4444;
}

div.stButton > button {
    background-color: #0d9488;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #0f766e;
    color: white;
}

[data-testid="stMetric"] {
    background: #172438;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #263b54;
}

[data-testid="stMetricValue"] {
    color: #2dd4bf;
}

hr {
    border-color: #263b54;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL CONFIGURATION
# =====================================================

CLASSIFICATION_THRESHOLD = 0.635

FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "final_diabetes_model.pkl"
    )

    return model


@st.cache_resource
def load_explainer():

    model = load_model()

    return shap.TreeExplainer(model)


model = load_model()
explainer = load_explainer()


# =====================================================
# DASHBOARD HEADER
# =====================================================

st.markdown("""
# 🩺 AI-Based Diabetes Risk Prediction

### Machine Learning Powered Health Risk Analysis

An intelligent machine learning application
for estimating diabetes risk using health
and lifestyle indicators.
""")

st.info(
    "Educational risk estimation system. "
    "This application does not provide a medical diagnosis."
)

st.divider()


# =====================================================
# SIDEBAR - PATIENT DETAILS
# =====================================================

st.sidebar.title("👤 Patient Details")

st.sidebar.caption(
    "Enter health and lifestyle information"
)


def yes_no(label):

    value = st.sidebar.selectbox(
        label,
        ["No", "Yes"],
        key=label
    )

    return 1 if value == "Yes" else 0


with st.sidebar:

    with st.expander("❤️ Medical History", expanded=True):

        high_bp = yes_no("High Blood Pressure")
        high_chol = yes_no("High Cholesterol")
        chol_check = yes_no("Cholesterol Check")
        stroke = yes_no("Previous Stroke")
        heart_disease = yes_no("Heart Disease")
        smoker = yes_no("Smoker")

    with st.expander("🏃 Lifestyle Details", expanded=True):

        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=100.0,
            value=25.0,
            step=0.5
        )

        physical_activity = yes_no("Physical Activity")
        fruits = yes_no("Consumes Fruits")
        veggies = yes_no("Consumes Vegetables")
        heavy_alcohol = yes_no("Heavy Alcohol Consumption")

    with st.expander("🏥 Healthcare Details"):

        healthcare = yes_no("Has Healthcare Access")
        no_doc_cost = yes_no("Could Not Visit Doctor Due to Cost")
        difficulty_walking = yes_no("Difficulty Walking")

    with st.expander("🧬 Personal Information", expanded=True):

        general_health = st.select_slider(
            "General Health",
            options=[1, 2, 3, 4, 5],
            value=3,
            help="1 = Excellent, 5 = Poor"
        )

        mental_health = st.slider(
            "Poor Mental Health Days",
            0, 30, 0
        )

        physical_health = st.slider(
            "Poor Physical Health Days",
            0, 30, 0
        )

        sex = st.selectbox(
            "Sex",
            ["Female", "Male"]
        )

        age = st.selectbox(
            "Age Category",
            list(range(1, 14)),
            index=7,
            help="Dataset age category code"
        )

        education = st.selectbox(
            "Education Level",
            list(range(1, 7)),
            index=3
        )

        income = st.selectbox(
            "Income Category",
            list(range(1, 9)),
            index=4
        )

    predict_button = st.button(
        "🔍 Predict Diabetes Risk",
        use_container_width=True
    )


# =====================================================
# CREATE INPUT DATA
# =====================================================

input_data = pd.DataFrame([{

    "HighBP": high_bp,
    "HighChol": high_chol,
    "CholCheck": chol_check,
    "BMI": bmi,
    "Smoker": smoker,
    "Stroke": stroke,
    "HeartDiseaseorAttack": heart_disease,
    "PhysActivity": physical_activity,
    "Fruits": fruits,
    "Veggies": veggies,
    "HvyAlcoholConsump": heavy_alcohol,
    "AnyHealthcare": healthcare,
    "NoDocbcCost": no_doc_cost,
    "GenHlth": general_health,
    "MentHlth": mental_health,
    "PhysHlth": physical_health,
    "DiffWalk": difficulty_walking,
    "Sex": 1 if sex == "Male" else 0,
    "Age": age,
    "Education": education,
    "Income": income

}], columns=FEATURES)


# =====================================================
# PREDICTION
# =====================================================

if predict_button:

    try:

        probabilities = model.predict_proba(input_data)[0]

        risk_probability = float(probabilities[1])

        prediction = int(
            risk_probability >= CLASSIFICATION_THRESHOLD
        )

        percentage = risk_probability * 100

        # Risk category

        if percentage < 50:

            risk_category = "LOW RISK"
            risk_class = "low-risk"
            risk_icon = "🟢"

        elif percentage < 60:

            risk_category = "MEDIUM RISK"
            risk_class = "medium-risk"
            risk_icon = "🟡"

        else:

            risk_category = "HIGH RISK"
            risk_class = "high-risk"
            risk_icon = "🔴"


        prediction_label = (
            "Positive" if prediction == 1 else "Negative"
        )

        st.divider()

        st.header("📊 Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Estimated Probability",
                f"{percentage:.2f}%"
            )

        with col2:

            st.metric(
                "Classification",
                prediction_label
            )

        with col3:

            st.metric(
                "Classification Threshold",
                "63.5%"
            )

        st.markdown(
            f"""
            <div class="result-card {risk_class}">
                <h2>{risk_icon} {risk_category}</h2>
                <h3>{percentage:.2f}% Estimated Model Probability</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(
            min(max(risk_probability, 0.0), 1.0)
        )

        st.caption(
            "Classification: Positive when probability is "
            "at least 63.5%. Risk category is displayed "
            "separately using the specified probability ranges."
        )

        st.warning(
            "This is an ML-based estimate, not a medical diagnosis. "
            "Please consult a qualified healthcare professional."
        )

        with st.expander("View Patient Input Data"):

            display_data = input_data.copy()

            binary_columns = [
                "HighBP", "HighChol", "CholCheck",
                "Smoker", "Stroke", "HeartDiseaseorAttack",
                "PhysActivity", "Fruits", "Veggies",
                "HvyAlcoholConsump", "AnyHealthcare",
                "NoDocbcCost", "DiffWalk"
            ]

            for col in binary_columns:

                display_data[col] = display_data[col].map({
                    0: "No",
                    1: "Yes"
                })

            display_data["Sex"] = display_data["Sex"].map({
                0: "Female",
                1: "Male"
            })

            st.dataframe(
                display_data,
                use_container_width=True
            )


        # =================================================
        # SHAP EXPLANATION
        # =================================================

        st.divider()

        st.header("🔎 Prediction Explanation - SHAP")

        shap_values = explainer(input_data)

        values = np.asarray(shap_values.values)

        if values.ndim == 3:

            values = values[0, :, 1]

        else:

            values = values.reshape(-1)

        feature_values = values[:len(FEATURES)]

        shap_df = pd.DataFrame({

            "Feature": FEATURES,

            "SHAP Value": feature_values,

            "Feature Value": input_data.iloc[0].values

        })

        shap_df["Impact"] = np.where(
            shap_df["SHAP Value"] >= 0,
            "Increases model output",
            "Decreases model output"
        )

        shap_df["Absolute Impact"] = (
            shap_df["SHAP Value"].abs()
        )

        shap_df = shap_df.sort_values(
            "Absolute Impact",
            ascending=False
        )

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Top Contributing Features")

            st.dataframe(
                shap_df[
                    [
                        "Feature",
                        "Feature Value",
                        "SHAP Value",
                        "Impact"
                    ]
                ].head(10).round(4),
                use_container_width=True,
                hide_index=True
            )

        with right:

            st.subheader("SHAP Impact Chart")

            chart_data = shap_df.head(10).sort_values(
                "SHAP Value"
            )

            fig, ax = plt.subplots(figsize=(5, 3.5))

            ax.barh(
                chart_data["Feature"],
                chart_data["SHAP Value"]
            )

            ax.axvline(0, linewidth=0.8)

            ax.set_xlabel("SHAP Value")

            ax.set_ylabel("")

            ax.set_title("Feature Contributions")

            fig.tight_layout()

            st.pyplot(fig, use_container_width=False)

            plt.close(fig)

        st.caption(
            "SHAP values explain how features influence the "
            "model output. They do not establish medical causation."
        )


    except Exception as e:

        st.error(f"Prediction Error: {str(e)}")


# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.divider()

st.header("📌 Feature Importance")

st.caption(
    "Top 10 features contributing to the trained CatBoost model."
)

try:

    importance = model.feature_importances_

    importance_df = pd.DataFrame({

        "Feature": FEATURES,

        "Importance": importance

    }).sort_values(
        "Importance",
        ascending=False
    ).head(10)

    fig, ax = plt.subplots(figsize=(7, 3.5))

    ax.barh(
        importance_df["Feature"][::-1],
        importance_df["Importance"][::-1]
    )

    ax.set_xlabel("Importance")

    ax.set_title("Top 10 Important Features")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

except Exception as e:

    st.warning(f"Feature importance unavailable: {e}")


# =====================================================
# MODEL COMPARISON
# =====================================================

st.divider()

st.header("📈 Model Performance Comparison")

st.caption(
    "Comparison of tuned models using held-out test data."
)

comparison_data = pd.DataFrame({

    "Model": [
        "CatBoost",
        "XGBoost",
        "LightGBM"
    ],

    "Accuracy": [
        0.801214,
        0.793972,
        0.798764
    ],

    "Precision": [
        0.387977,
        0.378836,
        0.383317
    ],

    "Recall": [
        0.624610,
        0.641383,
        0.620009
    ],

    "F1 Score": [
        0.478644,
        0.476327,
        0.473744
    ],

    "ROC-AUC": [
        0.825363,
        0.823681,
        0.823456
    ],

    "PR-AUC": [
        0.441244,
        0.441941,
        0.439322
    ]

})

selected_metric = st.selectbox(

    "Select Evaluation Metric",

    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC"
    ]

)

comparison_sorted = comparison_data.sort_values(
    selected_metric,
    ascending=False
)

best_model_name = comparison_sorted.iloc[0]["Model"]

st.success(
    f"Best model for {selected_metric}: {best_model_name}"
)

st.dataframe(
    comparison_sorted.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1 Score": "{:.2%}",
        "ROC-AUC": "{:.4f}",
        "PR-AUC": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

fig, ax = plt.subplots(figsize=(7, 3))

ax.bar(
    comparison_data["Model"],
    comparison_data[selected_metric]
)

ax.set_ylabel(selected_metric)

ax.set_title(f"Model Comparison - {selected_metric}")

fig.tight_layout()

st.pyplot(fig, use_container_width=False)

plt.close(fig)


# =====================================================
# FINAL MODEL EVALUATION
# =====================================================

st.divider()

st.header("🏆 Final CatBoost Model Evaluation")

st.caption(
    "Held-out test-set performance using the original 63.5% threshold."
)

metric_values = {

    "Accuracy": "80.12%",

    "Precision": "38.80%",

    "Recall": "62.46%",

    "F1 Score": "47.86%",

    "ROC-AUC": "0.8254",

    "PR-AUC": "0.4412"

}

cols = st.columns(3)

for i, (name, value) in enumerate(metric_values.items()):

    with cols[i % 3]:

        st.metric(name, value)


# =====================================================
# CONFUSION MATRIX
# =====================================================

st.subheader("Confusion Matrix")

cm = np.array([

    [32740, 6638],

    [2529, 4208]

])

fig, ax = plt.subplots(figsize=(4.5, 3.5))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=[
        "Predicted Negative",
        "Predicted Positive"
    ],

    yticklabels=[
        "Actual Negative",
        "Actual Positive"
    ],

    ax=ax,

    cbar=False

)

ax.set_xlabel("Predicted Label")

ax.set_ylabel("Actual Label")

ax.set_title("CatBoost Confusion Matrix")

fig.tight_layout()

st.pyplot(fig, use_container_width=False)

plt.close(fig)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI-Based Diabetes Risk Prediction | "
    "Machine Learning Project | "
    "Final Model: CatBoost"
)

st.caption(
    "For educational and research purposes only. "
    "Not intended to replace professional medical advice."
)