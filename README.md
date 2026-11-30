# Reliable and Robust Explainable AI for Healthcare Prediction

## Project Overview

This project investigates the reliability and robustness of Explainable Artificial Intelligence (XAI) techniques in healthcare prediction.

It compares SHAP and LIME explanations under two different conditions: ordinary perturbations and clinically constrained perturbations. The objective is to understand whether explanations remain meaningful and consistent when input changes follow realistic clinical constraints.

A machine learning-based prediction system is developed using the UCI Heart Disease dataset, with an interactive Streamlit dashboard for exploring predictions and explanations.

## Objectives

- Develop machine learning models for heart disease prediction.
- Compare SHAP and LIME explainability techniques.
- Evaluate explanation reliability under different perturbation strategies.
- Investigate the impact of clinically constrained perturbations on explanation quality.
- Provide interpretable model predictions through an interactive dashboard.

## Dataset

**Dataset:** UCI Heart Disease Dataset

- Total records: 303
- Total features: 13 input features
- Target variable: Heart disease presence
- Class 0: 164 records
- Class 1: 139 records

The dataset contains clinical attributes such as age, sex, chest pain type, resting blood pressure, cholesterol, maximum heart rate, and other relevant medical measurements.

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

The project evaluates two classification algorithms:

1. Random Forest
2. XGBoost

### Model Performance

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 88.52% | 86.89% |
| ROC-AUC | 0.9562 | 0.9383 |

These results represent the project's reported evaluation results.

## Explainable AI Techniques

### SHAP

SHAP (SHapley Additive exPlanations) explains model predictions by estimating the contribution of individual features.

### LIME

LIME (Local Interpretable Model-Agnostic Explanations) provides locally interpretable explanations for individual predictions.

### Perturbation Strategies

The project investigates two approaches:

- **Ordinary Perturbations:** Input features are modified without additional clinical constraints.
- **Clinically Constrained Perturbations:** Input changes are restricted to maintain more realistic clinical values and relationships.

The explanations generated under these conditions are compared to investigate their reliability and robustness.

## Interactive Dashboard

The Streamlit dashboard provides an interface for exploring:

- Heart disease predictions.
- Machine learning model outputs.
- SHAP explanations.
- LIME explanations.
- Explanation comparisons under different perturbation conditions.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/shifaaashiff-glitch/Healthcare-XAI.git
cd Healthcare-XAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost shap lime matplotlib streamlit
```

### 5. Run the dashboard

```bash
streamlit run app.py
```

## Disclaimer

This project is developed for academic and research purposes. It is not intended to replace professional medical advice, diagnosis, or clinical decision-making.

## Author

**Shifa KN**

B.Tech – Computer Science and Engineering  
Artificial Intelligence and Machine Learning
