import pandas as pd
from pathlib import Path

file_path = Path("data/processed.cleveland.data")

columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "num"
]

df = pd.read_csv(
    file_path,
    header=None,
    names=columns,
    na_values="?",
    skipinitialspace=True
)

for col in columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns=["num"])

output_path = Path("data/heart_disease_cleaned.csv")
df.to_csv(output_path, index=False)

print("Dataset shape:", df.shape)
print("Missing values before imputation:", df.isnull().sum().sum())
print("Target distribution:")
print(df["target"].value_counts().sort_index())
print("Saved to:", output_path)