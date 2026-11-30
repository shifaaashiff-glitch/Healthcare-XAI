import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="COVID-19 Healthcare XAI",
    page_icon="🧬",
    layout="wide"
)

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

FEATURES = [
    "SEX",
    "AGE",
    "PNEUMONIA",
    "DIABETES",
    "COPD",
    "ASTHMA",
    "INMSUPR",
    "HIPERTENSION",
    "OTHER_DISEASE",
    "CARDIOVASCULAR",
    "OBESITY",
    "RENAL_CHRONIC",
    "TOBACCO"
]

BINARY_FEATURES = [
    feature for feature in FEATURES if feature not in ["SEX", "AGE"]
]

MODEL_PATHS = {
    "Random Forest": DATA_DIR / "covid_random_forest.joblib",
    "XGBoost": DATA_DIR / "covid_xgboost.joblib"
}


# =====================================================
# 2. LOAD DATA
# =====================================================

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_DIR / "covid_icu_cleaned.csv")


@st.cache_data
def load_test_data():
    return pd.read_csv(DATA_DIR / "covid_test_data.csv")


@st.cache_data
def load_performance():
    return pd.read_csv(DATA_DIR / "covid_model_results.csv")


@st.cache_data
def load_stability():
    return pd.read_csv(
        RESULTS_DIR / "covid_stability" / "stability_results.csv"
    )


# =====================================================
# 3. LOAD MODELS
# =====================================================

@st.cache_resource
def load_models():

    models = {}

    for name, path in MODEL_PATHS.items():

        models[name] = joblib.load(path)

    return models


# =====================================================
# 4. LOAD EXPLAINERS
# =====================================================

@st.cache_resource
def load_lime_explainers():

    test_df = load_test_data()
    X_test = test_df[FEATURES]

    models = load_models()

    explainers = {}

    for name, model in models.items():

        preprocessor = model.named_steps["preprocessor"]

        transformed_data = np.asarray(
            preprocessor.transform(X_test)
        )

        feature_names = list(
            preprocessor.get_feature_names_out()
        )

        explainers[name] = LimeTabularExplainer(
            training_data=transformed_data,
            feature_names=feature_names,
            class_names=["No ICU", "ICU"],
            mode="classification",
            discretize_continuous=False,
            random_state=42
        )

    return explainers


# =====================================================
# 5. INITIALIZE APPLICATION
# =====================================================

try:

    dataset = load_dataset()
    test_data = load_test_data()
    performance = load_performance()
    stability = load_stability()

    models = load_models()

    lime_explainers = load_lime_explainers()

except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.info(
        "Check the data and results folders "
        "and make sure all required files exist."
    )

    st.stop()


X_test = test_data[FEATURES]


# =====================================================
# 6. APPLICATION HEADER
# =====================================================

st.title("COVID-19 Healthcare Explainable AI Dashboard")

st.caption(
    "Evaluating SHAP and LIME Reliability "
    "for Retrospective COVID-19 ICU Classification"
)

st.warning(
    "Research prototype for educational purposes only. "
    "This application is not a medical diagnostic tool "
    "and must not be used for clinical decisions."
)


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Project Overview",
        "COVID-19 ICU Prediction",
        "SHAP Explanation",
        "LIME Explanation",
        "Stability Experiment",
        "Model Performance"
    ]
)


# =====================================================
# 8. PROJECT OVERVIEW
# =====================================================

if page == "Project Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Records",
        f"{len(dataset):,}"
    )

    col2.metric(
        "Input Features",
        len(FEATURES)
    )

    col3.metric(
        "ML Models",
        len(models)
    )

    st.divider()

    st.subheader("Research Objective")

    st.write(
        "This research evaluates the reliability and stability "
        "of SHAP and LIME explanations for COVID-19 ICU "
        "classification."
    )

    st.write(
        "The study compares explanation stability under "
        "ordinary perturbations and age-only constrained "
        "perturbations."
    )

    st.subheader("Dataset Information")

    st.write(
        "The dataset contains hospitalized patients with "
        "confirmed COVID-19 and known ICU outcomes."
    )

    st.write(
        "**Target:** ICU admission"
    )

    st.write(
        "- 0 = Not admitted to ICU"
    )

    st.write(
        "- 1 = Admitted to ICU"
    )

    st.subheader("Machine Learning Models")

    st.write(
        "**Random Forest:** An ensemble model that combines "
        "multiple decision trees."
    )

    st.write(
        "**XGBoost:** A gradient-boosting model that builds "
        "trees sequentially."
    )

    st.subheader("Explainability Methods")

    st.write(
        "**SHAP:** Explains how individual features contribute "
        "to a model prediction."
    )

    st.write(
        "**LIME:** Explains an individual prediction using "
        "a locally interpretable approximation."
    )

    st.subheader("Input Features")

    st.dataframe(
        pd.DataFrame({"Feature": FEATURES}),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        dataset[FEATURES + ["target"]].head(10),
        use_container_width=True
    )


# =====================================================
# 9. COVID-19 ICU PREDICTION
# =====================================================

elif page == "COVID-19 ICU Prediction":

    st.header("COVID-19 ICU Classification")

    st.write(
        "Enter patient characteristics to explore "
        "the predictions made by the trained models."
    )

    st.info(
        "Unknown feature values are handled by the "
        "preprocessing pipeline used during model training."
    )

    with st.form("covid_prediction_form"):

        st.subheader("Patient Information")

        sex = st.selectbox(
            "Sex",
            ["Male", "Female", "Unknown"]
        )

        age = st.number_input(
            "Age",
            min_value=0,
            max_value=105,
            value=55,
            step=1
        )

        st.subheader("Medical Conditions")

        user_values = {}

        labels = {
            "PNEUMONIA": "Pneumonia",
            "DIABETES": "Diabetes",
            "COPD": "COPD",
            "ASTHMA": "Asthma",
            "INMSUPR": "Immunosuppression",
            "HIPERTENSION": "Hypertension",
            "OTHER_DISEASE": "Other Disease",
            "CARDIOVASCULAR": "Cardiovascular Disease",
            "OBESITY": "Obesity",
            "RENAL_CHRONIC": "Chronic Renal Disease",
            "TOBACCO": "Tobacco Use"
        }

        col1, col2 = st.columns(2)

        for index, feature in enumerate(BINARY_FEATURES):

            container = col1 if index % 2 == 0 else col2

            with container:

                user_values[feature] = st.selectbox(
                    labels[feature],
                    ["Yes", "No", "Unknown"],
                    key=f"input_{feature}"
                )

        st.subheader("Model Selection")

        selected_model = st.selectbox(
            "Choose prediction model",
            ["Random Forest", "XGBoost"]
        )

        submitted = st.form_submit_button(
            "Predict ICU Classification"
        )

    if submitted:

        input_values = {}

        if sex == "Male":
            input_values["SEX"] = 0

        elif sex == "Female":
            input_values["SEX"] = 1

        else:
            input_values["SEX"] = np.nan

        input_values["AGE"] = age

        for feature, value in user_values.items():

            if value == "Yes":
                input_values[feature] = 1

            elif value == "No":
                input_values[feature] = 0

            else:
                input_values[feature] = np.nan

        input_df = pd.DataFrame(
            [input_values],
            columns=FEATURES
        )

        model = models[selected_model]

        prediction = int(
            model.predict(input_df)[0]
        )

        probabilities = model.predict_proba(input_df)[0]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        if prediction == 1:

            col1.error("Predicted Class: ICU")

        else:

            col1.success("Predicted Class: No ICU")

        col2.metric(
            "Model probability for ICU class",
            f"{probabilities[1] * 100:.2f}%"
        )

        st.write(
            "**Selected Model:**",
            selected_model
        )

        st.write(
            "**Model Output:**",
            "ICU admission" if prediction == 1
            else "No ICU admission"
        )

        st.caption(
            "The displayed probability is a model output, "
            "not a clinically validated estimate of patient risk."
        )

        st.warning(
            "This result is generated by a retrospective "
            "research model. It is not a medical diagnosis."
        )


# =====================================================
# 10. SHAP EXPLANATION
# =====================================================

elif page == "SHAP Explanation":

    st.header("SHAP Explanation")

    st.write(
        "Explore feature contributions for individual "
        "records from the COVID-19 test dataset."
    )

    selected_model = st.selectbox(
        "Select Model",
        ["Random Forest", "XGBoost"],
        key="shap_model"
    )

    selected_index = st.number_input(
        "Select Test Record",
        min_value=0,
        max_value=len(X_test) - 1,
        value=0,
        step=1,
        key="shap_index"
    )

    if st.button("Generate SHAP Explanation"):

        with st.spinner("Generating SHAP explanation..."):

            try:

                model = models[selected_model]

                preprocessor = model.named_steps["preprocessor"]

                classifier = model.named_steps["classifier"]

                row = X_test.iloc[[int(selected_index)]]

                transformed_row = np.asarray(
                    preprocessor.transform(row)
                )

                feature_names = list(
                    preprocessor.get_feature_names_out()
                )

                explainer = shap.TreeExplainer(classifier)

                shap_values = explainer.shap_values(
                    transformed_row
                )

                if isinstance(shap_values, list):

                    values = np.asarray(
                        shap_values[1]
                    ).reshape(-1)

                else:

                    values = np.asarray(shap_values)

                    if values.ndim == 3:

                        values = values[0, :, 1]

                    elif values.ndim == 2:

                        values = values[0]

                    values = values.reshape(-1)

                importance_df = pd.DataFrame({

                    "Feature": feature_names,

                    "SHAP Value": values,

                    "Absolute SHAP Value": np.abs(values)

                }).sort_values(
                    "Absolute SHAP Value",
                    ascending=False
                )

                prediction = int(
                    model.predict(row)[0]
                )

                st.subheader("Prediction")

                st.write(
                    "Model:",
                    selected_model
                )

                st.write(
                    "Prediction:",
                    "ICU" if prediction == 1 else "No ICU"
                )

                st.subheader("Feature Contributions")

                plot_df = importance_df.head(10).sort_values(
                    "Absolute SHAP Value"
                )

                fig, ax = plt.subplots(figsize=(10, 6))

                ax.barh(
                    plot_df["Feature"],
                    plot_df["SHAP Value"]
                )

                ax.set_xlabel("SHAP Value")

                ax.set_title(
                    f"{selected_model} - SHAP Feature Contributions"
                )

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                st.subheader("SHAP Values")

                st.dataframe(
                    importance_df,
                    use_container_width=True,
                    hide_index=True
                )

            except Exception as error:

                st.error(
                    f"SHAP explanation failed: {error}"
                )


# =====================================================
# 11. LIME EXPLANATION
# =====================================================

elif page == "LIME Explanation":

    st.header("LIME Explanation")

    st.write(
        "Generate a local explanation for an individual "
        "COVID-19 ICU classification."
    )

    selected_model = st.selectbox(
        "Select Model",
        ["Random Forest", "XGBoost"],
        key="lime_model"
    )

    selected_index = st.number_input(
        "Select Test Record",
        min_value=0,
        max_value=len(X_test) - 1,
        value=0,
        step=1,
        key="lime_index"
    )

    if st.button("Generate LIME Explanation"):

        with st.spinner("Generating LIME explanation..."):

            try:

                model = models[selected_model]

                preprocessor = model.named_steps["preprocessor"]

                classifier = model.named_steps["classifier"]

                row = X_test.iloc[[int(selected_index)]]

                transformed_row = np.asarray(
                    preprocessor.transform(row)
                )

                explainer = lime_explainers[selected_model]

                explanation = explainer.explain_instance(

                    data_row=transformed_row[0],

                    predict_fn=classifier.predict_proba,

                    num_features=len(FEATURES),

                    num_samples=5000

                )

                prediction = int(
                    model.predict(row)[0]
                )

                st.subheader("Prediction")

                st.write(
                    "Model:",
                    selected_model
                )

                st.write(
                    "Prediction:",
                    "ICU" if prediction == 1 else "No ICU"
                )

                st.subheader("LIME Feature Contributions")

                explanation_list = explanation.as_list(
                    label=1
                )

                lime_df = pd.DataFrame(
                    explanation_list,
                    columns=[
                        "Feature Condition",
                        "Contribution"
                    ]
                )

                st.dataframe(
                    lime_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig = explanation.as_pyplot_figure(
                    label=1
                )

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

            except Exception as error:

                st.error(
                    f"LIME explanation failed: {error}"
                )


# =====================================================
# 12. STABILITY EXPERIMENT
# =====================================================

elif page == "Stability Experiment":

    st.header("SHAP and LIME Stability Experiment")

    st.write(
        "This section displays the actual results "
        "of the COVID-19 explanation stability experiment."
    )

    st.info(
        "The experiment uses 20 test samples per model "
        "and two repetitions for each perturbation condition."
    )

    st.subheader("Mean Explanation Stability")

    summary = (
        stability.groupby(
            ["model", "experiment"]
        )[
            ["shap_spearman", "lime_spearman"]
        ]
        .mean()
        .reset_index()
    )

    summary = summary.rename(
        columns={
            "model": "Model",
            "experiment": "Perturbation",
            "shap_spearman": "SHAP Stability",
            "lime_spearman": "LIME Stability"
        }
    )

    st.dataframe(
        summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Prediction Preservation Rate")

    preservation = (
        stability.groupby(
            ["model", "experiment"]
        )["prediction_preserved"]
        .mean()
        .reset_index()
    )

    preservation.columns = [
        "Model",
        "Perturbation",
        "Prediction Preservation Rate"
    ]

    preservation["Prediction Preservation Rate"] *= 100

    preservation["Prediction Preservation Rate"] = (
        preservation["Prediction Preservation Rate"].round(2)
    )

    st.dataframe(
        preservation,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("SHAP vs LIME Comparison")

    method_comparison = summary.melt(
        id_vars=["Model", "Perturbation"],
        value_vars=[
            "SHAP Stability",
            "LIME Stability"
        ],
        var_name="Explanation Method",
        value_name="Mean Spearman Correlation"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for method in method_comparison["Explanation Method"].unique():

        subset = method_comparison[
            method_comparison["Explanation Method"] == method
        ]

        labels = (
            subset["Model"] + "\n" + subset["Perturbation"]
        )

        ax.bar(
            labels,
            subset["Mean Spearman Correlation"],
            label=method
        )

    ax.set_ylabel("Mean Spearman Correlation")

    ax.set_title(
        "SHAP and LIME Explanation Stability"
    )

    ax.legend()

    ax.tick_params(
        axis="x",
        rotation=25
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Individual Experiment Results")

    st.dataframe(
        stability,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Stability Results",
        data=stability.to_csv(index=False),
        file_name="covid_stability_results.csv",
        mime="text/csv"
    )

    st.caption(
        "Ordinary perturbations modify all transformed features. "
        "The constrained perturbation modifies age only. "
        "Neither condition establishes clinical validity."
    )


# =====================================================
# 13. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    st.write(
        "The following metrics are taken directly "
        "from the saved COVID-19 model evaluation results."
    )

    st.subheader("Performance Metrics")

    st.dataframe(
        performance.round(4),
        use_container_width=True,
        hide_index=True
    )

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "Balanced_Accuracy",
        "ROC_AUC",
        "PR_AUC"
    ]

    st.subheader("Model Comparison Chart")

    x = np.arange(len(metrics))

    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, (_, row) in enumerate(performance.iterrows()):

        values = [
            float(row[metric])
            for metric in metrics
        ]

        positions = (
            x + (index - (len(performance) - 1) / 2) * width
        )

        bars = ax.bar(
            positions,
            values,
            width,
            label=row["Model"]
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8
        )

    ax.set_title(
        "COVID-19 ICU Classification Model Performance"
    )

    ax.set_ylabel("Score")

    ax.set_xticks(x)

    ax.set_xticklabels(
        metrics,
        rotation=25,
        ha="right"
    )

    ax.set_ylim(0, 1.15)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.warning(
        "The models have limited predictive performance. "
        "In particular, precision is low. These results "
        "should not be interpreted as clinical validation."
    )


# =====================================================
# 14. SIDEBAR FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "COVID-19 Healthcare XAI Research Prototype"
)

st.sidebar.caption(
    "SHAP | LIME | Random Forest | XGBoost"
)