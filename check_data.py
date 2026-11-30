import pandas as pd
import os

file_path = "data/processed.cleveland.data"

columns = [
"age", "sex", "cp", "trestbps", "chol", "fbs",
"restecg", "thalach", "exang", "oldpeak", "slope",
"ca", "thal", "num"
]

if not os.path.exists(file_path):
    print("Dataset file not found!")
    print("Expected path:", os.path.abspath(file_path))
else:
    df = pd.read_csv(
file_path,
header=None,
names=columns,
na_values="?",
skipinitialspace=True
)

file_path,
header=None,
names=columns,
na_values="?",
skipinitialspace=True


print("\nDATASET LOADED SUCCESSFULLY!")
print("Dataset shape:", df.shape)

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nTARGET DISTRIBUTION:")
print(df["num"].value_counts().sort_index())

print("\nDATA TYPES:")
print(df.dtypes)