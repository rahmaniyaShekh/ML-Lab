"""
Experiment 08: Write a program to implement Logistic Regression for a sample training data set stored as a .CSV file. Compute the accuracy of the classifier.
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def main():
    print("="*60)
    print("EXPERIMENT 08: LOGISTIC REGRESSION CLASSIFIER FROM CSV")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nDataset Preview:")
    print(df.head())

    X = df[['Exam1_Score', 'Exam2_Score']].values
    y = df['Admitted'].values

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Scikit-Learn Logistic Regression
    clf = LogisticRegression(solver='lbfgs')
    clf.fit(X_train, y_train)

    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_pred_train) * 100
    test_acc = accuracy_score(y_test, y_pred_test) * 100

    print(f"\nTraining Accuracy: {train_acc:.2f}%")
    print(f"Test Accuracy:     {test_acc:.2f}%")

    print("\nModel Coefficients:")
    print(f"Intercept:    {clf.intercept_[0]:.4f}")
    print(f"Coefficients: {clf.coef_[0]}")

    print("\nClassification Report (Test Data):")
    print(classification_report(y_test, y_pred_test, zero_division=0))

    print("\nExperiment 08 executed successfully!")

if __name__ == "__main__":
    main()
