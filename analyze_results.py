import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")

input_path = DATA_DIR / "model_comparison_results.csv"
output_path = DATA_DIR / "stability_statistical_analysis.csv"

if not input_path.exists():
    raise FileNotFoundError(
        f"Results file not found: {input_path}"
    )

df = pd.read_csv(input_path)

required_columns = [
    "model",
    "experiment",
    "shap_spearman",
    "lime_spearman"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

metrics = ["shap_spearman", "lime_spearman"]

for metric in metrics:
    df[metric] = pd.to_numeric(
        df[metric],
        errors="coerce"
    )

print("\nSTABILITY STATISTICAL ANALYSIS")
print("=" * 60)

print("Total recorded comparisons:", len(df))
print("\nMissing values in stability metrics:")
print(df[metrics].isna().sum())

summary = (
    df.groupby(["model", "experiment"])[metrics]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(4)
)

print("\nSUMMARY STATISTICS")
print("=" * 60)
print(summary.to_string())

summary.to_csv(output_path)

print(f"\nStatistical summary saved to: {output_path}")

print("\nCOMPARISON: CONSTRAINED MINUS ORDINARY")
print("=" * 60)

for model_name in sorted(df["model"].dropna().unique()):

    model_df = df[df["model"] == model_name]

    print(f"\nModel: {model_name}")

    for metric in metrics:

        ordinary = model_df.loc[
            model_df["experiment"] == "Ordinary",
            metric
        ].dropna()

        constrained = model_df.loc[
            model_df["experiment"] == "Age-only constrained",
            metric
        ].dropna()

        if ordinary.empty or constrained.empty:
            print(f"{metric}: insufficient data")
            continue

        difference = constrained.mean() - ordinary.mean()

        print(f"{metric}:")
        print(f"  Ordinary mean:    {ordinary.mean():.4f}")
        print(f"  Constrained mean: {constrained.mean():.4f}")
        print(f"  Mean difference:  {difference:+.4f}")

print("\nAnalysis completed.")
print(
    "Note: These descriptive statistics do not establish "
    "statistical significance or clinical validity."
)
