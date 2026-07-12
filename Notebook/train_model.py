import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

print("Step 1: Loading Dataset...")

df = pd.read_csv('../Dataset/train.csv')

print("Step 2: Data Preprocessing (Handling missing values)...")

cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Credit_History']
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)

print("Step 3: Feature Engineering...")

df.drop('Loan_ID', axis=1, inplace=True)


le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print("Step 4: Data Balancing using SMOTE...")

smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

print("Step 5: Train-Test Split & Scaling...")
X_train, X_test, y_train, y_test = train_test_split(X_balanced, y_balanced, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


if not os.path.exists('../Model'):
    os.makedirs('../Model')


with open('../Model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Step 6: Model Training (Training 3 Models)...")
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

best_model = None
best_accuracy = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc*100:.2f}%")
    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

print(f"\nStep 7: Saving the Best Model with {best_accuracy*100:.2f}% accuracy...")
with open('../Model/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print("\nSuccess! Model training complete. Model and Scaler saved in 'Model' folder.")