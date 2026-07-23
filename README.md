# Loan Approval Prediction using Machine Learning

A machine learning project designed to automate the loan eligibility process based on customer details. This project implements an end-to-end classification pipeline, including missing value imputation, categorical feature encoding, model training, and performance benchmarking using standardized classification metrics.

## Project Overview
Manual verification of loan applications can be time-consuming and prone to human error. This project addresses the challenge by analyzing key applicant criteria—such as credit history, applicant income, co-applicant income, loan amount, and employment status—to instantly forecast whether a loan request will be approved or rejected.

## Objectives
- Predict whether a financial loan application will be approved.
- Handle missing values and encode categorical features effectively.
- Train multiple machine learning classification models and compare their accuracy.
- Evaluate model reliability using confusion matrices and standard metrics.

## Tech Stack & Libraries Used
- **Language:** Python
- **Environment:** Jupyter Notebook 
- **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn

## Workflow & Key Steps Performed
1. **Data Collection:** Sourced applicant historical records from the target repository.
2. **Data Preprocessing:** Imputed missing values (using mode for categorical and median for numerical columns) and scaled continuous numeric features.
3. **Feature Encoding:** Converted text fields (e.g., Gender, Married, Education) into numerical representations using One-Hot and Label Encoding.
4. **Exploratory Data Analysis (EDA):** Visualized distribution trends and mapped relationships between credit history scores and approval rates.
5. **Model Training:** Implemented multiple supervised classification algorithms to analyze binary target outcomes.
6. **Model Evaluation:** Benchmarked test sets across multiple performance indicators.

## Machine Learning Models Compared
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Evaluation Metrics Used
- Accuracy Score
- Confusion Matrix
- Precision, Recall, and F1-Score

## Dataset Source
The dataset used for building this model is sourced from Kaggle:
[Loan Prediction Problem Dataset](https://kaggle.com)

## Results & Final Outcome
The predictive framework successfully highlights that credit history is the single most dominant factor influencing loan approvals. By evaluating and tuning different classification algorithms, the final optimized model provides a highly reliable tool for automating the screening process with minimized default risks.
