# Reliable and Robust Explainable AI for Healthcare Prediction

## Project Overview

This project investigates the reliability and robustness of Explainable Artificial Intelligence (XAI) techniques in healthcare prediction.

Machine learning models can predict the likelihood of heart disease, but their predictions alone do not explain why a particular outcome was produced. Explainability techniques such as SHAP and LIME provide insights into the contribution of individual features. However, these explanations may change when input values are slightly modified.

This research evaluates the stability of SHAP and LIME explanations using Random Forest and XGBoost models. It compares ordinary perturbations with range-constrained perturbations to understand how different input modification strategies affect explanation stability.

An interactive Streamlit dashboard is also developed to present model predictions and explainability results.

## Research Objectives

- Develop machine learning models for heart disease prediction.
- Investigate the reliability of SHAP and LIME explanations.
- Compare explanation stability under ordinary and range-constrained perturbations.
- Evaluate explanation stability using Spearman rank correlation.
- Examine the behaviour of Random Forest and XGBoost under different perturbation conditions.
- Develop an interactive dashboard for exploring predictions and explanations.

## Dataset

**Dataset:** UCI Heart Disease Dataset  
**Subset:** Cleveland

The research uses the Cleveland subset of the UCI Heart Disease dataset.

| Dataset Information | Details |
|---|---|
| Total records | 303 |
| Total columns | 14 |
| Input features | 13 |
| Target variable | Heart disease presence |
| Class 0 | 164 records |
| Class 1 | 139 records |

The dataset contains clinical attributes such as:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Serum cholesterol
- Fasting blood sugar
- Resting electrocardiographic results
- Maximum heart rate achieved
- Exercise-induced angina
- ST depression
- Slope of the peak exercise ST segment
- Number of major vessels
- Thalassemia

The target variable represents the presence or absence of heart disease.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- LIME
- Matplotlib
- Streamlit

## Machine Learning Models

Two tree-based classification algorithms are used:

### 1. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting.

### 2. XGBoost

XGBoost is a gradient boosting algorithm that builds decision trees sequentially to improve predictive performance.

## Explainable AI Techniques

### SHAP

SHAP (SHapley Additive exPlanations) explains model predictions by estimating the contribution of individual input features to a prediction.

### LIME

LIME (Local Interpretable Model-Agnostic Explanations) explains individual predictions by approximating the model locally using an interpretable model.

Both techniques are evaluated to investigate how consistently they rank important features when the input data changes.

## Proposed Evaluation Methodology

The research evaluates explanation stability under two perturbation strategies.

### 1. Ordinary Perturbations

Input features are modified using ordinary perturbation procedures to examine how explanations respond to changes in patient attributes.

### 2. Range-Constrained Perturbations

Input features are modified within predefined ranges to restrict the changes made to individual attributes.

### Prediction-Preserving Evaluation

The comparison focuses on perturbations where the model's predicted class remains unchanged. This helps examine explanation stability without mixing it with changes in the predicted outcome.

### Evaluation Metric

**Spearman Rank Correlation**

Spearman rank correlation is used to measure the consistency of feature-importance rankings between original and perturbed inputs.

A higher correlation indicates greater consistency in feature rankings.

## Experimental Results

### Predictive Performance

The reported predictive performance is:

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Random Forest | 88.52% | 0.9562 |
| XGBoost | 86.89% | 0.9383 |

Random Forest achieved higher accuracy and ROC-AUC than XGBoost in the reported experiment.

### Explanation Stability Results

The improved experiment produced 359 prediction-preserving comparisons.

The mean Spearman rank correlation results are:

| Model | Explanation Method | Ordinary Perturbations | Range-Constrained Perturbations |
|---|---|---:|---:|
| Random Forest | SHAP | 0.9867 | 0.9885 |
| Random Forest | LIME | 0.9068 | 0.9125 |
| XGBoost | SHAP | 0.9802 | 0.9815 |
| XGBoost | LIME | 0.8594 | 0.8507 |

### Key Findings

- SHAP achieved higher explanation-ranking stability than LIME across both models and perturbation strategies.
- Range-constrained perturbations slightly improved SHAP stability for both models.
- Random Forest showed a small improvement in LIME stability under range-constrained perturbations.
- XGBoost showed a decrease in LIME stability under range-constrained perturbations.
- The effect of perturbation strategies depends on the model and explanation method.

These results demonstrate why explanation stability should be evaluated rather than assumed.

## Interactive Dashboard

The project includes a Streamlit-based dashboard designed to make the model predictions and explainability analysis easier to explore.

The dashboard supports the exploration of:

- Heart disease prediction results.
- Random Forest and XGBoost model outputs.
- SHAP explanations.
- LIME explanations.
- Explanation stability comparisons.
- Ordinary and range-constrained perturbation results.

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/shifaaashiff-glitch/Healthcare-XAI.git
cd Healthcare-XAI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost shap lime matplotlib streamlit
```

### 5. Run the Dashboard

If the dashboard entry-point file is named `app.py`, run:

```bash
streamlit run app.py
```

If your dashboard file has a different name, replace `app.py` with its actual filename.

## Limitations

- The experiments use a relatively small dataset containing 303 records.
- The findings depend on the selected dataset, models, and experimental configuration.
- Range-constrained perturbations do not guarantee clinically valid combinations of patient attributes.
- Spearman rank correlation evaluates ranking stability, not clinical correctness or explanation faithfulness.
- External dataset validation and clinical expert evaluation are not included.

## Future Scope

- Evaluate additional healthcare datasets.
- Investigate more machine learning models and explainability techniques.
- Develop more clinically justified perturbation strategies.
- Perform experiments across multiple data splits.
- Include external validation and clinical expert feedback.
- Explore additional explanation evaluation metrics.

## Disclaimer

This project is developed for academic and research purposes. It is not a medical diagnostic system and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

Stable feature rankings do not necessarily establish clinical correctness or medical validity.

## Author

**Shifa KN**

B.Tech – Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning
