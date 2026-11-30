import pandas as pd
import numpy as np
import joblib
import shap
import warnings

from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

DATA_DIR = Path("data")
RANDOM_STATE = 42

# Load the dataset
df = pd.read_csv(DATA_DIR / "heart_disease_cleaned.csv")

X = df.drop(columns=["target"])
y = df["target"]
feature_names = list(X.columns)

# Split before fitting the imputer
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# Fit imputation using training data only
imputer = SimpleImputer(strategy="median")
X_train = pd.DataFrame(
    imputer.fit_transform(X_train_raw),
    columns=feature_names,
    index=X_train_raw.index
)

X_test = pd.DataFrame(
    imputer.transform(X_test_raw),
    columns=feature_names,
    index=X_test_raw.index
)

# Load updated pipeline models
models = {
    "Random Forest": joblib.load(DATA_DIR / "random_forest.joblib"),
    "XGBoost": joblib.load(DATA_DIR / "xgboost.joblib")
}

# LIME uses the imputed training data
lime_explainer = LimeTabularExplainer(
    X_train.to_numpy(),
    feature_names=feature_names,
    class_names=["No Heart Disease", "Heart Disease"],
    mode="classification",
    random_state=RANDOM_STATE
)


def get_classifier(pipeline):
    return pipeline.named_steps["classifier"]


def predict_with_names(model, data):
    data_df = pd.DataFrame(data, columns=feature_names)
    return model.predict_proba(data_df)


def get_shap_values(explainer, row):
    values = explainer.shap_values(row)

    if isinstance(values, list):
        values = values[1]
    else:
        values = np.asarray(values)

        if values.ndim == 3:
            values = values[:, :, 1]

    return np.abs(
        np.asarray(values).reshape(-1, len(feature_names))[0]
    )


def get_lime_values(model, row):
    explanation = lime_explainer.explain_instance(
        row.to_numpy().ravel(),
        lambda data: predict_with_names(model, data),
        num_features=len(feature_names),
        labels=(1,),
        num_samples=500
    )

    weights = dict(explanation.as_map()[1])

    return np.abs(np.array([
        weights.get(i, 0.0)
        for i in range(len(feature_names))
    ]))


def ranking_correlation(original, changed):
    result = spearmanr(original, changed).statistic

    if not np.isfinite(result):
        return np.nan

    return float(result)


def perturb(row, experiment, rng):
    changed = row.copy()

    numeric_features = [
        "age", "trestbps", "chol", "thalach", "oldpeak"
    ]

    limits = {
        "age": (20, 100),
        "trestbps": (80, 250),
        "chol": (80, 600),
        "thalach": (50, 220),
        "oldpeak": (0, 10)
    }

    for col in numeric_features:
        change = rng.normal(0, X_train[col].std() * 0.05)
        value = changed[col] + change

        if experiment == "Range-constrained":
            low, high = limits[col]
            value = np.clip(value, low, high)

        changed[col] = value

    return changed


rng = np.random.default_rng(RANDOM_STATE)
results = []

sample_count = min(30, len(X_test))
repeats = 3

for model_name, model in models.items():
    print(f"\nEvaluating model: {model_name}", flush=True)

    classifier = get_classifier(model)

    # SHAP explains the underlying tree classifier.
    # Inputs are imputed consistently with model training.
    shap_explainer = shap.TreeExplainer(classifier)

    for sample_id in range(sample_count):
        print(
            f"{model_name}: sample {sample_id + 1}/{sample_count}",
            flush=True
        )

        original = X_test.iloc[sample_id].copy()
        original_df = pd.DataFrame([original], columns=feature_names)

        original_prediction = model.predict(original_df)[0]

        original_shap = get_shap_values(
            shap_explainer, original_df
        )

        original_lime = get_lime_values(model, original)

        for experiment in ["Ordinary", "Range-constrained"]:
            for repeat in range(repeats):
                changed = perturb(original, experiment, rng)

                changed_df = pd.DataFrame(
                    [changed], columns=feature_names
                )

                changed_prediction = model.predict(changed_df)[0]

                # Keep only prediction-preserving comparisons
                if changed_prediction != original_prediction:
                    continue

                changed_shap = get_shap_values(
                    shap_explainer, changed_df
                )

                changed_lime = get_lime_values(model, changed)

                results.append({
                    "model": model_name,
                    "sample_id": sample_id,
                    "experiment": experiment,
                    "repeat": repeat,
                    "prediction": int(original_prediction),
                    "shap_spearman": ranking_correlation(
                        original_shap, changed_shap
                    ),
                    "lime_spearman": ranking_correlation(
                        original_lime, changed_lime
                    )
                })

results_df = pd.DataFrame(
    results,
    columns=[
        "model",
        "sample_id",
        "experiment",
        "repeat",
        "prediction",
        "shap_spearman",
        "lime_spearman"
    ]
)

output_path = DATA_DIR / "model_comparison_results.csv"
results_df.to_csv(output_path, index=False)

print("\nEXPERIMENT COMPLETED")
print("Prediction-preserving comparisons:", len(results_df))

if not results_df.empty:
    print("\nMean explanation stability:")
    print(
        results_df.groupby(["model", "experiment"])[
            ["shap_spearman", "lime_spearman"]
        ].mean().round(4)
    )
else:
    print("No prediction-preserving comparisons were found.")

print(f"\nResults saved to {output_path}")