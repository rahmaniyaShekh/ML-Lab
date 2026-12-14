"""
Experiment 11: Implement k-Nearest Neighbors (k-NN) algorithm for classification. Print correct and wrong predictions and confusion matrix parameters.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


def main():
    print("=" * 60)
    print("EXPERIMENT 11: k-NEAREST NEIGHBORS (k-NN) & CONFUSION MATRIX")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[["Feature1", "Feature2"]].values
    y = df["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42
    )

    k = 3
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    print(f"\n--- Prediction Breakdown (k = {k}) ---")
    correct = 0
    wrong = 0
    for idx in range(len(y_test)):
        actual = y_test[idx]
        pred = y_pred[idx]
        status = "CORRECT" if actual == pred else "WRONG"
        if actual == pred:
            correct += 1
        else:
            wrong += 1
        print(
            f"Sample {idx+1}: Features={X_test[idx]} | Actual={actual} | Predicted={pred} | [{status}]"
        )

    print(f"\nTotal Correct Predictions: {correct}")
    print(f"Total Wrong Predictions:   {wrong}")

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print("\n--- Confusion Matrix Parameters ---")
    print(f"Confusion Matrix Array:\n{cm}")
    print(f"True Negatives  (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"True Positives  (TP): {tp}")
    print(f"Precision:            {precision:.4f}")
    print(f"Recall:               {recall:.4f}")
    print(f"F1-Score:             {f1:.4f}")

    # Plot Confusion Matrix Heatmap
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual True Label")
    plt.title(f"k-NN Confusion Matrix (k={k})")

    plot_path = os.path.join(os.path.dirname(__file__), "confusion_matrix_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nConfusion matrix plot saved successfully to {plot_path}")

    print("\nExperiment 11 executed successfully!")


if __name__ == "__main__":
    main()
