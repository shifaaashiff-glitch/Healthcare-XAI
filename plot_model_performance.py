import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# Load actual experimental results
input_file = Path("data/covid_model_results.csv")
output_dir = Path("results/covid_model_performance")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_file)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "Balanced_Accuracy",
    "ROC_AUC",
    "PR_AUC"
]

# Display the actual values used
print("\nMODEL PERFORMANCE DATA:")
print(df[["Model"] + metrics].to_string(index=False))

# Create comparison chart
x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))

for i, (_, row) in enumerate(df.iterrows()):
    values = [float(row[m]) for m in metrics]
    positions = x + (i - (len(df) - 1) / 2) * width

    bars = ax.bar(
        positions,
        values,
        width,
        label=row["Model"]
    )

    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

ax.set_title("COVID-19 ICU Classification: Model Performance")
ax.set_ylabel("Score")
ax.set_xlabel("Evaluation Metrics")
ax.set_xticks(x)
ax.set_xticklabels(metrics, rotation=25, ha="right")
ax.set_ylim(0, 1.15)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save figures
fig.savefig(output_dir / "model_performance_comparison.png", dpi=300)
fig.savefig(output_dir / "model_performance_comparison.pdf")

plt.close(fig)

print("\nFigures saved successfully:")
print(output_dir / "model_performance_comparison.png")
print(output_dir / "model_performance_comparison.pdf")
