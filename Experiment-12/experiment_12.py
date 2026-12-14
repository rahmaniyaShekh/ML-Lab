"""
Experiment 12: Implement Naive Bayesian classifier for a sample dataset. Compute accuracy, precision, and recall.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def main():
    print("=" * 60)
    print("EXPERIMENT 12: NAIVE BAYESIAN CLASSIFIER")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nDataset Sample:")
    print(df.head())

    X = df[["Glucose", "BloodPressure", "Age"]].values
    y = df["Diabetes"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42, stratify=y
    )

    gnb = GaussianNB()
    gnb.fit(X_train, y_train)

    y_pred = gnb.predict(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, zero_division=0) * 100
    rec = recall_score(y_test, y_pred, zero_division=0) * 100
    f1 = f1_score(y_test, y_pred, zero_division=0) * 100

    print("\n--- Classifier Evaluation Metrics ---")
    print(f"Accuracy:  {acc:.2f}%")
    print(f"Precision: {prec:.2f}%")
    print(f"Recall:    {rec:.2f}%")
    print(f"F1-Score:  {f1:.2f}%")

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Plot Gaussian Feature Distributions
    plt.figure(figsize=(8, 4))
    glucose_0 = X[y == 0, 0]
    glucose_1 = X[y == 1, 0]

    plt.hist(glucose_0, alpha=0.5, label="Class 0 (Non-Diabetic)", color="blue", density=True)
    plt.hist(glucose_1, alpha=0.5, label="Class 1 (Diabetic)", color="red", density=True)
    plt.title("Gaussian Naive Bayes Feature Density (Glucose)")
    plt.xlabel("Glucose Level")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "naive_bayes_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nNaive Bayes plot saved successfully to {plot_path}")

    print("\nExperiment 12 executed successfully!")


if __name__ == "__main__":
    main()
