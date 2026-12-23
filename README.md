# Customer Churn Prediction System

**An End-to-End Machine Learning Project for Predicting Customer Churn Using Classification Algorithms and Data Analytics.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 1. Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave a company's services (Churn) or continue using them (Not Churn).

The system analyzes customer demographics, account information, subscription services, contract types and billing details to identify customers who may be at risk of leaving.

This project uses multiple Machine Learning classification algorithms to compare model performance and select a suitable model for customer churn prediction.

The project also includes an interactive Streamlit dashboard for data analysis, customer predictions and model performance visualization.

## 2. Problem Statement

Customer churn is a major challenge for subscription-based businesses.

Losing customers can negatively affect business revenue and long-term growth.

The objective of this project is to develop a Machine Learning system that identifies customers who are likely to discontinue their services.

By analyzing historical customer information, the system helps understand churn patterns and supports data-driven customer retention decisions.

## 3. Project Objectives

- Analyze customer churn patterns using EDA.
- Clean and preprocess customer data.
- Perform feature engineering.
- Train multiple classification algorithms.
- Compare Machine Learning model performance.
- Predict customer churn probability.
- Identify important features associated with churn.
- Build an interactive Streamlit dashboard.
- Deploy the application online.

## 4. Dataset Information

**Dataset:** IBM Telco Customer Churn Dataset

**Source:** IBM Telco Customer Churn

Dataset Link: https://github.com/IBM/telco-customer-churn-on-icp4d

Dataset Information:

- Total Records: 7,043 customers.
- Target Variable: Churn.
- Customer Demographics.
- Account Information.
- Internet Services.
- Contract Information.
- Billing Information.
- Subscription Services.

The target variable identifies whether a customer has churned or not.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data Analysis |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| XGBoost | Gradient Boosting |
| Plotly | Interactive Charts |
| Streamlit | Web Application |
| Joblib | Model Serialization |
| GitHub | Version Control and Hosting |

## 6. Project Workflow

1. Dataset Collection
2. Data Loading
3. Data Cleaning
4. Exploratory Data Analysis (EDA)
5. Data Preprocessing
6. Feature Engineering
7. Train-Test Split
8. Machine Learning Model Training
9. Model Evaluation
10. Model Comparison
11. Feature Importance Analysis
12. Model Saving
13. Streamlit Dashboard Development
14. GitHub Deployment

## 7. Machine Learning Algorithms

The project implements the following classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier

The models are evaluated and compared to identify a suitable model for customer churn prediction.

## 8. Model Evaluation

The classification models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score
- Precision-Recall AUC

Model comparison results are available in:

`model_comparison.csv`

Feature importance results are available in:

`feature_importance.csv`

All performance values should be interpreted using the actual evaluation results generated during model training.

## 9. Streamlit Dashboard Features

The application includes:

### Home Dashboard
- Project overview
- Dataset information
- Customer statistics
- Churn overview

### Data Analysis
- Customer churn distribution
- Contract analysis
- Monthly charges analysis
- Customer tenure analysis
- Payment method analysis
- Feature importance visualization

### Customer Churn Prediction
- Interactive customer input form
- Churn / Not Churn prediction
- Churn probability
- Customer risk categorization

### Model Performance
- Classification model comparison
- Evaluation metrics
- Confusion matrix
- Performance visualizations

## 10. Project Structure

```text
CUSTOMER-CHURN-PREDICTION/
│
├── app.py
├── churn_utils.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── best_churn_model.joblib
├── preprocessing_pipeline.joblib
├── model_metadata.joblib
│
├── feature_importance.csv
├── model_comparison.csv
│
└── telco_customer_churn.csv
```

## 11. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/shavejs626-stack/CUSTOMER-CHURN-PREDICTION.git
```

Navigate to the project directory:

```bash
cd CUSTOMER-CHURN-PREDICTION
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your local browser.

## 12. Live Application

**Live Demo:** Add your deployed Streamlit Community Cloud URL here after successful deployment.

## 13. Screenshots

Add screenshots of:

- Home Dashboard
- Data Analysis Dashboard
- Customer Churn Prediction
- Model Performance Dashboard

## 14. Learning Outcomes

Through this project, I developed practical knowledge of:

- Python Programming
- Data Analysis using Pandas and NumPy
- Exploratory Data Analysis
- Data Visualization
- Data Preprocessing
- Feature Engineering
- Classification Algorithms
- Machine Learning Model Evaluation
- Feature Importance Analysis
- Scikit-learn Pipelines
- Streamlit Application Development
- GitHub Project Management
- Machine Learning Deployment

## 15. Future Improvements

- Hyperparameter Optimization
- SHAP-based Model Explainability
- Probability Calibration
- Model Monitoring
- Improved Customer Risk Analysis
- Advanced Customer Retention Analytics

## 16. Author

**GitHub:** [@shavejs626-stack](https://github.com/shavejs626-stack)

---

**Project:** Customer Churn Prediction System

**Domain:** Artificial Intelligence and Machine Learning

**Level:** Intermediate

**Status:** Development and Deployment
