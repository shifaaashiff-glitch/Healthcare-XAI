import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load actual experimental results
df = pd.read_csv(
    "results/covid_stability/stability_results.csv"
)

# Calculate mean stability scores
summary = df.groupby(
    ["model", "experiment"]
)[
    ["shap_spearman", "lime_spearman"]
].mean()

print("\nACTUAL STABILITY RESULTS")
print(summary.round(4))

# Prepare chart data
labels = [
    f"{model}\n{experiment}"
    for model, experiment in summary.index
]

shap_values = summary["shap_spearman"].values
lime_values = summary["lime_spearman"].values

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

x = range(len(labels))
width = 0.35

ax.bar(
    [i - width / 2 for i in x],
    shap_values,
    width,
    label="SHAP"
)

ax.bar(
    [i + width / 2 for i in x],
    lime_values,
    width,
    label="LIME"
)

ax.set_title(
    "SHAP and LIME Explanation Stability Comparison",
    fontsize=13
)

ax.set_ylabel("Mean Spearman Rank Correlation")
ax.set_xlabel("Model and Perturbation Condition")

ax.set_xticks(list(x))
ax.set_xticklabels(labels)

ax.set_ylim(-0.1, 1.1)

ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save figures inside project
output_dir = Path("results/covid_stability")

plt.savefig(
    output_dir / "stability_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    output_dir / "stability_comparison.pdf",
    bbox_inches="tight"
)

plt.close()

print("\nStability comparison figures saved successfully.")