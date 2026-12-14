"""
Experiment 13: Implement Support Vector Machine (SVM) and estimate test performance through accuracy, AUC, and ROC curve.
Dataset: LISS-III multispectral pixels (bands B1-B4) with binary land-cover class Target (1 / 2).
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_curve, auc, confusion_matrix, classification_report

def main():
    print("="*60)
    print("EXPERIMENT 13: SUPPORT VECTOR MACHINE (SVM), ROC CURVE & AUC")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    feature_cols = ['B1', 'B2', 'B3', 'B4']
    X = df[feature_cols].values
    y = df['Target'].values
    positive_class = 2

    print(f"\nDataset Shape: {df.shape}")
    print(f"Features: {feature_cols}")
    print(f"Class Distribution: {df['Target'].value_counts().sort_index().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)
    print(f"Train Samples: {len(X_train)} | Test Samples: {len(X_test)}")

    # Standardize band values, then train RBF-kernel SVM
    svm_model = make_pipeline(StandardScaler(), SVC(kernel='rbf', random_state=42))
    svm_model.fit(X_train, y_train)

    y_pred = svm_model.predict(X_test)
    # Signed distance to the decision boundary; positive values favour the positive class
    y_scores = svm_model.decision_function(X_test)

    accuracy = accuracy_score(y_test, y_pred) * 100

    # Calculate Receiver Operating Characteristic (ROC) & Area Under Curve (AUC)
    fpr, tpr, thresholds = roc_curve(y_test, y_scores, pos_label=positive_class)
    roc_auc = auc(fpr, tpr)

    print("\n--- Model Performance Summary ---")
    print(f"SVM Test Accuracy:      {accuracy:.2f}%")
    print(f"Area Under Curve (AUC): {roc_auc:.4f}")

    print("\nConfusion Matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Plot ROC Curve
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'SVM ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guessing')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) - LISS-III')
    plt.legend(loc="lower right")

    plot_path = os.path.join(os.path.dirname(__file__), "roc_curve.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"ROC curve plot successfully saved to {plot_path}")

    print("\nExperiment 13 executed successfully!")

if __name__ == "__main__":
    main()
