import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path


# 1. LOAD TEST DATA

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

Path("results/covid_lime").mkdir(
    parents=True,
    exist_ok=True
)


# 3. LOAD MODELS

models = {
    "Random Forest": "data/covid_random_forest.joblib",
    "XGBoost": "data/covid_xgboost.joblib"
}


# 4. GENERATE LIME EXPLANATIONS

for name, path in models.items():

    print("\nGenerating LIME explanation:", name)

    model = joblib.load(path)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Apply existing preprocessing
    X_transformed = preprocessor.transform(X)

    X_transformed = np.asarray(X_transformed)

    feature_names = preprocessor.get_feature_names_out()

    # Create LIME explainer
    explainer = LimeTabularExplainer(
        training_data=X_transformed,
        feature_names=feature_names,
        class_names=["No ICU", "ICU"],
        mode="classification",
        discretize_continuous=False,
        random_state=42
    )

    # Select one test record
    sample = X_transformed[0]

    # Generate explanation
    explanation = explainer.explain_instance(
        data_row=sample,
        predict_fn=classifier.predict_proba,
        num_features=len(feature_names),
        num_samples=5000
    )

    filename = name.lower().replace(" ", "_")

    # Save HTML explanation
    explanation.save_to_file(
        f"results/covid_lime/{filename}_explanation.html"
    )

    # Save PNG explanation
    fig = explanation.as_pyplot_figure(label=1)

    plt.tight_layout()

    plt.savefig(
        f"results/covid_lime/{filename}_explanation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("LIME explanation saved successfully.")


print("\nAll LIME experiments completed.")