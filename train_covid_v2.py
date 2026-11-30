import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# 1. LOAD DATASET

df = pd.read_csv("data/covid_icu_cleaned.csv")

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
y = df["target"]
groups = df["profile_group"]


# 2. CREATE TRAINING AND TEST SETS

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_val_idx, test_idx = next(
    outer_splitter.split(X, y, groups)
)

X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]
groups_test = groups.iloc[test_idx]


# 3. CREATE TRAINING AND VALIDATION SETS

inner_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=43
)

train_rel_idx, val_rel_idx = next(
    inner_splitter.split(
        X_train_val,
        y_train_val,
        groups_train_val
    )
)

X_train = X_train_val.iloc[train_rel_idx]
y_train = y_train_val.iloc[train_rel_idx]
groups_train = groups_train_val.iloc[train_rel_idx]

X_val = X_train_val.iloc[val_rel_idx]
y_val = y_train_val.iloc[val_rel_idx]
groups_val = groups_train_val.iloc[val_rel_idx]


# 4. CHECK GROUP SEPARATION

assert set(groups_train).isdisjoint(set(groups_val))
assert set(groups_train).isdisjoint(set(groups_test))
assert set(groups_val).isdisjoint(set(groups_test))

print("=" * 60)
print("COVID-19 ICU CLASSIFICATION - VERSION 2")
print("=" * 60)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nTraining ICU distribution:")
print(y_train.value_counts())

print("\nValidation ICU distribution:")
print(y_val.value_counts())

print("\nTesting ICU distribution:")
print(y_test.value_counts())

print("\nGroup overlap: None")


# 5. DEFINE PREPROCESSOR

binary_features = [
    col for col in features if col != "AGE"
]


def create_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "age",
                SimpleImputer(strategy="median"),
                ["AGE"]
            ),
            (
                "binary",
                SimpleImputer(strategy="most_frequent"),
                binary_features
            )
        ]
    )


# 6. DEFINE MODELS

positive_count = (y_train == 1).sum()
negative_count = (y_train == 0).sum()

scale_pos_weight = negative_count / positive_count

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# 7. TRAIN, SELECT THRESHOLD AND TEST

results = []

for name, classifier in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    # Select threshold using validation data
    val_probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.05, 0.96, 0.01)
    threshold_scores = []

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        score = balanced_accuracy_score(
            y_val,
            val_predictions
        )

        threshold_scores.append(score)

    best_index = np.argmax(threshold_scores)
    best_threshold = thresholds[best_index]

    print("\nSelected threshold:", round(best_threshold, 2))
    print(
        "Validation balanced accuracy:",
        round(threshold_scores[best_index], 4)
    )

    # Evaluate on untouched test data
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        test_predictions
    )

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    print("\nTEST RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

    results.append({
        "Model": name,
        "Threshold": best_threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Balanced_Accuracy": balanced_acc,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        {
            "model": model,
            "threshold": best_threshold
        },
        f"data/covid_v2_{filename}.joblib"
    )


# 8. SAVE RESULTS

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/covid_v2_model_results.csv",
    index=False
)

test_data = X_test.copy()
test_data["target"] = y_test.values

test_data.to_csv(
    "data/covid_v2_test_data.csv",
    index=False
)


# 9. FINAL OUTPUT

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nNew models saved successfully.")
print("Results: data/covid_v2_model_results.csv")
print("Test data: data/covid_v2_test_data.csv")