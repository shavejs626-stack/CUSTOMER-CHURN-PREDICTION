# Customer Churn Prediction System
![Python](https://img.shields.io/badge/Python-3-blue) ![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

## Overview and problem
Predicts whether a telecom customer is likely to churn, so retention teams can act early.

## Objectives
EDA, leakage-free preprocessing, model comparison, explainable predictions, web app.

## Tech
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, Plotly, Streamlit.

## Dataset
IBM Telco Customer Churn (7,043 rows): https://github.com/IBM/telco-customer-churn-on-icp4d

## Workflow
Cleaning, EDA, feature engineering, imputation, scaling, one-hot encoding, stratified split.

## Models and metrics
Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost. Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC. Results: reports/model_comparison.csv. Feature importance: reports/feature_importance.csv.

## Features
Dashboard, charts, prediction form, risk category, model performance.

## Structure
app.py, churn_utils.py, requirements.txt, data/, models/, reports/, notebooks/

## Run
pip install -r requirements.txt
streamlit run app.py

## Live demo
_Add your link_

## Screenshots
_Add screenshots_

## Learning outcomes
End-to-end ML: analysis to deployment.

## Future improvements
Probability calibration, hyperparameter tuning, monitoring, SHAP.

## Author
_Your name_
