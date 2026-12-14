"""
Experiment 08: Write a program to implement Logistic Regression for a sample training data set stored as a .CSV file. Compute the accuracy of the classifier.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def main():
    print("=" * 60)
    print("EXPERIMENT 08: LOGISTIC REGRESSION CLASSIFIER FROM CSV")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nDataset Preview:")
    print(df.head())

    X = df[["Exam1_Score", "Exam2_Score"]].values
    y = df["Admitted"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    clf = LogisticRegression(solver="lbfgs")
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

    # Plot Decision Boundary
    plt.figure(figsize=(6, 5))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], color="red", marker="o", s=70, label="Not Admitted")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], color="green", marker="^", s=70, label="Admitted")

    x1_min, x1_max = X[:, 0].min() - 5, X[:, 0].max() + 5
    x2_min, x2_max = X[:, 1].min() - 5, X[:, 1].max() + 5
    xx1, xx2 = np.meshgrid(
        np.linspace(x1_min, x1_max, 100), np.linspace(x2_min, x2_max, 100)
    )
    Z = clf.predict(np.c_[xx1.ravel(), xx2.ravel()]).reshape(xx1.shape)

    plt.contourf(xx1, xx2, Z, alpha=0.2, cmap="RdYlGn")
    plt.xlabel("Exam 1 Score")
    plt.ylabel("Exam 2 Score")
    plt.title("Logistic Regression Decision Boundary")
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "logistic_regression_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nLogistic regression plot saved successfully to {plot_path}")

    print("\nExperiment 08 executed successfully!")


if __name__ == "__main__":
    main()
