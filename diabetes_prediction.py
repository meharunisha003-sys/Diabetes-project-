# diabetes_prediction.py
# Diabetes prediction project (Pima Indians dataset)
# Make sure diabetes.csv is in the same folder as this file.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os

def main():
    # 1. Load dataset
    fname = 'diabetes.csv'
    if not os.path.exists(fname):
        raise FileNotFoundError(f"Cannot find '{fname}'. Put diabetes.csv in the same folder as this script.")
    df = pd.read_csv(fname)
    print("Loaded dataset with shape:", df.shape)
    print(df.head())

    # 2. Quick info
    print("\nColumn info:")
    print(df.info())
    print("\nOutcome value counts:")
    print(df['Outcome'].value_counts())

    # 3. Handle invalid zero values in certain columns
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    print("\nCounts of zero values before replacement:")
    print((df[cols_with_zeros] == 0).sum())

    for col in cols_with_zeros:
        median_val = df.loc[df[col] != 0, col].median()
        df.loc[df[col] == 0, col] = median_val

    print("\nCounts of zero values after replacement:")
    print((df[cols_with_zeros] == 0).sum())

    # 4. Correlation heatmap (save figure)
    plt.figure(figsize=(9,7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f")
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig('correlation_matrix.png')
    plt.close()
    print("\nSaved correlation heatmap as correlation_matrix.png")

    # 5. Prepare data for modeling
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain shape: {X_train.shape} | Test shape: {X_test.shape}")

    # 6. Scale features (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 7. Train logistic regression
    log_model = LogisticRegression(max_iter=500, random_state=42)
    log_model.fit(X_train_scaled, y_train)
    print("\nTrained Logistic Regression model.")

    # 8. Predict and evaluate (Logistic Regression)
    y_pred = log_model.predict(X_test_scaled)
    print("\nLogistic Regression Evaluation:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # 9. Train Random Forest for comparison
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    print("\nRandom Forest Evaluation:")
    print("Accuracy:", accuracy_score(y_test, y_pred_rf))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
    print("Classification Report:\n", classification_report(y_test, y_pred_rf))

    # 10. Save best model + scaler
    joblib.dump(log_model, 'logistic_model.pkl')
    joblib.dump(rf, 'random_forest_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("\nSaved: logistic_model.pkl, random_forest_model.pkl, scaler.pkl")

    # 11. Example: predict single sample from test set (first row)
    sample = X_test.iloc[0].values.reshape(1, -1)
    sample_scaled = scaler.transform(sample)
    print("\nExample single-sample prediction (first test row):")
    print("Actual label:", int(y_test.iloc[0]))
    print("Logistic predicted:", int(log_model.predict(sample_scaled)[0]))
    print("Random Forest predicted:", int(rf.predict(sample)[0]))  # RF used raw features

if __name__ == '__main__':
    main()
