# 🏦 FinTech Loan Approval Prediction System

## 📌 Project Overview
This Capstone Project is a Machine Learning-based web application that predicts whether a loan application should be approved or rejected based on the applicant's financial and demographic profile. It evaluates risk using historical data and provides a visual probability score.

## 🧑‍💻 Lead Developers
1. **Raunak Mishra**
2. **Vinayak Pandey**

## ⚙️ Machine Learning Lifecycle Followed
1. **Data Collection:** Kaggle Loan Prediction Dataset.
2. **Data Preprocessing:** Handled missing values (Mode/Median) and encoded categorical variables.
3. **Data Balancing:** Applied SMOTE to handle imbalanced target classes.
4. **Model Building:** Trained Logistic Regression, Random Forest, and XGBoost.
5. **Model Evaluation:** Selected XGBoost as the best-performing model based on accuracy.
6. **Deployment:** Deployed using Streamlit with a highly customized interactive UI and Plotly Gauge charts.

## 📂 Project Folder Structure
```text
Loan_Approval_Project/
│
├── Dataset/          # Contains the train.csv dataset
├── Notebook/         # Contains model training scripts (train_model.py)
├── Model/            # Contains saved best_model.pkl and scaler.pkl
├── Streamlit_App/    # Contains the main app.py file for the dashboard
├── Documentation/    # Contains project reports and screenshots
└── README.md         # Project description and instructions