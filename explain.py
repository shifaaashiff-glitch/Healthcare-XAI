import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/heart_disease_cleaned.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load("data/random_forest.joblib")

print("Generating SHAP explanations...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, list):
    values = shap_values[1]
elif len(shap_values.shape) == 3:
    values = shap_values[:, :, 1]
else:
    values = shap_values

if values.ndim == 2 and values.shape[1] == X_test.shape[1]:
    plt.figure()
    shap.summary_plot(values, X_test, show=False)
    plt.savefig("data/shap_summary.png", bbox_inches="tight")
    plt.close()

print("SHAP summary saved to data/shap_summary.png")

print("Generating LIME explanation...")

lime_explainer = LimeTabularExplainer(
    X_train.to_numpy(),
    feature_names=list(X_train.columns),
    class_names=["No Heart Disease", "Heart Disease"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

sample = X_test.iloc[0]

lime_exp = lime_explainer.explain_instance(
    sample.to_numpy(),
    model.predict_proba,
    num_features=10
)

lime_exp.save_to_file("data/lime_explanation.html")

print("LIME explanation saved to data/lime_explanation.html")
print("SHAP and LIME explanations generated successfully!")