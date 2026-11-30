import pandas as pd
import numpy as np
from pathlib import Path

# File paths
RAW_PATH = Path("data/covid_data_raw.csv")
OUTPUT_PATH = Path("data/covid_icu_cleaned.csv")

# Load original dataset
df = pd.read_csv(RAW_PATH)

# Select hospitalized patients with confirmed COVID-19
df = df[
    (df["PATIENT_TYPE"] == 2) &
    (df["ICU"].isin([1, 2])) &
    (df["CLASIFFICATION_FINAL"].isin([1, 2, 3]))
].copy()

# Select input features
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

X = df[features].copy()

# Convert binary features:
# 1 = Yes / Female
# 2 = No / Male
binary_features = [col for col in features if col != "AGE"]

for col in binary_features:
    X[col] = X[col].replace({
        1: 1,
        2: 0,
        98: np.nan
    })

# Keep AGE as a numeric feature
X["AGE"] = pd.to_numeric(X["AGE"], errors="coerce")

# Create target:
# ICU = 1 means admitted to ICU
# ICU = 2 means not admitted to ICU
y = df["ICU"].map({
    1: 1,
    2: 0
})

# Create group identifiers from identical input profiles.
# These will help prevent duplicate profiles
# from appearing in both training and testing data.
groups = pd.util.hash_pandas_object(
    X,
    index=False
).astype(str)

# Create final dataset
cleaned_df = X.copy()
cleaned_df["target"] = y
cleaned_df["profile_group"] = groups

# Save processed dataset
cleaned_df.to_csv(OUTPUT_PATH, index=False)

# Display results
print("=" * 45)
print("COVID-19 DATA PREPROCESSING RESULTS")
print("=" * 45)

print("\nDataset shape:", cleaned_df.shape)

print("\nICU target distribution:")
print(cleaned_df["target"].value_counts().sort_index())

print("\nTarget percentages:")
print(cleaned_df["target"].value_counts(normalize=True) * 100)

print("\nMissing values:")
print(cleaned_df[features].isnull().sum())

print("\nUnique input profiles:", groups.nunique())

print("\nSaved successfully to:", OUTPUT_PATH)