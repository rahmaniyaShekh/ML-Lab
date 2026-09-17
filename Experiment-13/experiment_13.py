"""
Experiment 13: Implement Support Vector Machine (SVM) and estimate test performance through accuracy, AUC, and ROC curve.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_curve, auc

def main():
    print("="*60)
    print("EXPERIMENT 13: SUPPORT VECTOR MACHINE (SVM), ROC CURVE & AUC")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[['X1', 'X2']].values
    y = df['Target'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

    # Train SVM classifier with probability estimates enabled
    svm_model = SVC(kernel='rbf', probability=True, random_state=42)
    svm_model.fit(X_train, y_train)

    y_pred = svm_model.predict(X_test)
    y_probs = svm_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred) * 100

    # Calculate Receiver Operating Characteristic (ROC) & Area Under Curve (AUC)
    fpr, tpr, thresholds = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)

    print("\n--- Model Performance Summary ---")
    print(f"SVM Test Accuracy:      {accuracy:.2f}%")
    print(f"Area Under Curve (AUC): {roc_auc:.4f}")

    # Plot ROC Curve
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'SVM ROC Curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guessing')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")

    plot_path = os.path.join(os.path.dirname(__file__), "roc_curve.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"ROC curve plot successfully saved to {plot_path}")

    print("\nExperiment 13 executed successfully!")

if __name__ == "__main__":
    main()
