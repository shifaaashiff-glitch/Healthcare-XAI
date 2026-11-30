import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# Load test data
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

# Select 500 test samples
X_sample = X.sample(
    n=min(500, len(X)),
    random_state=42
)

# Create output folder
Path("results/covid_shap").mkdir(
    parents=True,
    exist_ok=True
)

models = {
    "Random Forest": "data/covid_random_forest.joblib",
    "XGBoost": "data/covid_xgboost.joblib"
}

# Generate SHAP explanations
for name, path in models.items():

    print("\nGenerating SHAP explanations:", name)

    model = joblib.load(path)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample)

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)

    explanation = explainer(X_transformed)

    shap_values = explanation.values

    # Select positive class for Random Forest if necessary
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # Summary plot
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        show=False
    )

    plt.savefig(
        f"results/covid_shap/{name.lower().replace(' ', '_')}_summary.png",
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    # Feature importance plot
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )

    plt.savefig(
        f"results/covid_shap/{name.lower().replace(' ', '_')}_importance.png",
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print("SHAP plots saved successfully.")

print("\nAll SHAP experiments completed.")