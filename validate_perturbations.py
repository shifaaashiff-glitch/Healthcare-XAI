import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")

df = pd.read_csv(DATA_DIR / "heart_disease_cleaned.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Random Forest": joblib.load(
        DATA_DIR / "random_forest.joblib"
    ),
    "XGBoost": joblib.load(
        DATA_DIR / "xgboost.joblib"
    )
}

numeric_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

limits = {
    "age": (20, 100),
    "trestbps": (80, 250),
    "chol": (80, 600),
    "thalach": (50, 220),
    "oldpeak": (0, 10)
}

rng = np.random.default_rng(42)

results = []

sample_count = min(100, len(X_test))

print("\nPERTURBATION VALIDATION")
print("=" * 50)
print("Samples per model:", sample_count)

for model_name, model in models.items():

    print(f"\nChecking {model_name}...")

    range_violations = 0
    categorical_violations = 0
    prediction_preserved = 0
    large_changes = 0
    total_numeric_checks = 0
    total_categorical_checks = 0

    for sample_id in range(sample_count):

        original = X_test.iloc[sample_id].copy()

        original_df = pd.DataFrame(
            [original],
            columns=X.columns
        )

        original_prediction = model.predict(original_df)[0]

        changed = original.copy()

        for col in numeric_features:

            noise = rng.normal(
                0,
                X_train[col].std() * 0.05
            )

            value = original[col] + noise

            low, high = limits[col]
            value = np.clip(value, low, high)

            changed[col] = value

        changed_df = pd.DataFrame(
            [changed],
            columns=X.columns
        )

        for col in numeric_features:

            low, high = limits[col]

            total_numeric_checks += 1

            if not low <= changed[col] <= high:
                range_violations += 1

            threshold = X_train[col].std() * 0.10

            if abs(changed[col] - original[col]) > threshold:
                large_changes += 1

        for col in categorical_features:

            total_categorical_checks += 1

            if changed[col] != original[col]:
                categorical_violations += 1

        changed_prediction = model.predict(changed_df)[0]

        if changed_prediction == original_prediction:
            prediction_preserved += 1

    results.append({
        "model": model_name,
        "samples_checked": sample_count,
        "numeric_range_checks": total_numeric_checks,
        "range_violations": range_violations,
        "categorical_checks": total_categorical_checks,
        "categorical_violations": categorical_violations,
        "prediction_preserved": prediction_preserved,
        "prediction_preservation_rate": (
            prediction_preserved / sample_count
        ),
        "large_feature_changes": large_changes
    })

    print("Samples checked:", sample_count)
    print("Range violations:", range_violations)
    print("Categorical violations:", categorical_violations)

    print(
        "Prediction-preserving samples:",
        f"{prediction_preserved}/{sample_count}"
    )

    print(
        "Prediction preservation rate:",
        f"{prediction_preserved / sample_count:.2%}"
    )

    print("Large feature changes:", large_changes)

results_df = pd.DataFrame(results)

output_path = DATA_DIR / "validation_results.csv"

results_df.to_csv(output_path, index=False)

print("\nMODEL VALIDATION SUMMARY")
print("=" * 50)

print(
    results_df[
        [
            "model",
            "samples_checked",
            "prediction_preservation_rate",
            "range_violations",
            "categorical_violations",
            "large_feature_changes"
        ]
    ].to_string(index=False)
)

print(f"\nResults saved to {output_path}")

print(
    "\nNote: These checks assess feature ranges, unchanged categorical "
    "values, and prediction preservation. They do not establish "
    "clinical validity."
)