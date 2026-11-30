import pandas as pd
import numpy as np
import joblib
import shap

from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from pathlib import Path


RANDOM_STATE = 42
SAMPLE_COUNT = 20
REPEATS = 2
LIME_SAMPLES = 1000

rng = np.random.default_rng(RANDOM_STATE)


# 1. LOAD COVID TEST DATA

df = pd.read_csv("data/covid_test_data.csv")

features = [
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

X = df[features]


# 2. CREATE OUTPUT FOLDER

Path("results/covid_stability").mkdir(
    parents=True,
    exist_ok=True
)


# 3. LOAD MODELS

models = {
    "Random Forest": "data/covid_random_forest.joblib",
    "XGBoost": "data/covid_xgboost.joblib"
}


# 4. STORE RESULTS

results = []


# 5. PROCESS EACH MODEL

for model_name, model_path in models.items():

    print("\nEvaluating:", model_name, flush=True)

    model = joblib.load(model_path)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_transformed = np.asarray(
        preprocessor.transform(X)
    )

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    # Identify the AGE feature
    age_index = feature_names.index("age__AGE")

    # Create SHAP explainer
    shap_explainer = shap.TreeExplainer(classifier)

    # Create LIME explainer
    lime_explainer = LimeTabularExplainer(
        training_data=X_transformed,
        feature_names=feature_names,
        class_names=["No ICU", "ICU"],
        mode="classification",
        discretize_continuous=False,
        random_state=RANDOM_STATE
    )

    def get_shap_importance(row):

        values = shap_explainer.shap_values(
            row.reshape(1, -1)
        )

        if isinstance(values, list):
            values = values[1]
        else:
            values = np.asarray(values)

            if values.ndim == 3:
                values = values[:, :, 1]

        return np.abs(
            np.asarray(values).reshape(-1, len(feature_names))[0]
        )

    def get_lime_importance(row):

        explanation = lime_explainer.explain_instance(
            data_row=row,
            predict_fn=classifier.predict_proba,
            num_features=len(feature_names),
            num_samples=LIME_SAMPLES
        )

        weights = dict(
            explanation.as_map()[1]
        )

        return np.abs(
            np.array([
                weights.get(i, 0.0)
                for i in range(len(feature_names))
            ])
        )

    # Select test samples
    sample_count = min(SAMPLE_COUNT, len(X_transformed))

    for sample_id in range(sample_count):

        print(
            f"{model_name}: sample {sample_id + 1}/{sample_count}",
            flush=True
        )

        original = X_transformed[sample_id].copy()

        original_shap = get_shap_importance(original)
        original_lime = get_lime_importance(original)

        for experiment in [
            "Ordinary",
            "Age-only constrained"
        ]:

            for repeat in range(REPEATS):

                changed = original.copy()

                if experiment == "Ordinary":

                    # Small random noise across all features
                    for i in range(len(changed)):

                        feature_std = np.std(
                            X_transformed[:, i]
                        )

                        changed[i] += rng.normal(
                            0,
                            max(feature_std * 0.05, 0.001)
                        )

                else:

                    # Change age only; preserve binary features
                    changed[age_index] += rng.normal(0, 1)

                    changed[age_index] = np.clip(
                        changed[age_index],
                        0,
                        105
                    )

                changed_df = changed.reshape(1, -1)

                original_prediction = classifier.predict(
                    original.reshape(1, -1)
                )[0]

                changed_prediction = classifier.predict(
                    changed_df
                )[0]

                changed_shap = get_shap_importance(changed)

                changed_lime = get_lime_importance(changed)

                shap_correlation = spearmanr(
                    original_shap,
                    changed_shap
                ).statistic

                lime_correlation = spearmanr(
                    original_lime,
                    changed_lime
                ).statistic

                results.append({

                    "model": model_name,
                    "sample_id": sample_id,
                    "experiment": experiment,
                    "repeat": repeat + 1,

                    "prediction_preserved": (
                        original_prediction == changed_prediction
                    ),

                    "shap_spearman": shap_correlation,
                    "lime_spearman": lime_correlation

                })


# 6. SAVE RESULTS

results_df = pd.DataFrame(results)

output_path = (
    "results/covid_stability/stability_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)


# 7. DISPLAY SUMMARY

print("\nSTABILITY EXPERIMENT COMPLETED")

print("\nMean explanation stability:")

summary = results_df.groupby(
    ["model", "experiment"]
)[
    ["shap_spearman", "lime_spearman"]
].mean()

print(summary.round(4))

print("\nPrediction preservation rate:")

print(
    results_df.groupby(
        ["model", "experiment"]
    )["prediction_preserved"].mean().round(4)
)

print("\nResults saved to:", output_path)
