import pandas as pd
import numpy as np
import joblib
import shap
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

df = pd.read_csv("data/heart_disease_cleaned.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load("data/random_forest.joblib")
explainer = shap.TreeExplainer(model)

feature_names = list(X.columns)

def get_shap_importance(row):
    values = explainer.shap_values(row)

    if isinstance(values, list):
        values = values[1]
    elif values.ndim == 3:
        values = values[:, :, 1]

    return np.abs(np.asarray(values).reshape(-1, len(feature_names))[0])

def make_ordinary_perturbation(row, rng):
    changed = row.copy()
    for col in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
        changed[col] += rng.normal(0, X_train[col].std() * 0.05)
    return changed

def make_constrained_perturbation(row, rng):
    changed = row.copy()
    limits = {
        "age": (20, 100),
        "trestbps": (80, 250),
        "chol": (80, 600),
        "thalach": (50, 220),
        "oldpeak": (0, 10)
    }

    for col, (low, high) in limits.items():
        value = changed[col] + rng.normal(0, X_train[col].std() * 0.05)
        changed[col] = np.clip(value, low, high)

    return changed

rng = np.random.default_rng(42)
results = []

for index in range(min(50, len(X_test))):
    original = X_test.iloc[[index]].copy()
    original_prediction = model.predict(original)[0]
    original_importance = get_shap_importance(original)

    for experiment, perturb_function in [
        ("Ordinary", make_ordinary_perturbation),
        ("Age-only constrained", make_constrained_perturbation)
    ]:
        perturbed = perturb_function(original.iloc[0], rng)
        perturbed_df = pd.DataFrame([perturbed], columns=feature_names)

        perturbed_prediction = model.predict(perturbed_df)[0]

        if perturbed_prediction != original_prediction:
            continue

        changed_importance = get_shap_importance(perturbed_df)

        correlation = spearmanr(
            original_importance, changed_importance
        ).statistic

        results.append({
            "sample": index,
            "experiment": experiment,
            "prediction": int(original_prediction),
            "spearman_correlation": correlation
        })

results_df = pd.DataFrame(results)
results_df.to_csv("data/perturbation_results.csv", index=False)

print("Perturbation experiments completed.")
print("Prediction-preserving comparisons:", len(results_df))

if not results_df.empty:
    print("\nMean SHAP ranking correlation:")
    print(results_df.groupby("experiment")["spearman_correlation"].mean())

print("\nResults saved to data/perturbation_results.csv")
