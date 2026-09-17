"""
Experiment 16: Given a dataset, implement Ensemble learning (Bagging and Boosting) different architectures and compare performance.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(model, name, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return {
        "Architecture": name,
        "Accuracy (%)": accuracy_score(y_te, preds) * 100,
        "Precision (%)": precision_score(y_te, preds, zero_division=0) * 100,
        "Recall (%)": recall_score(y_te, preds, zero_division=0) * 100,
        "F1-Score (%)": f1_score(y_te, preds, zero_division=0) * 100
    }

def main():
    print("="*60)
    print("EXPERIMENT 16: ENSEMBLE LEARNING (BAGGING VS BOOSTING)")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[['A', 'B', 'C', 'D']].values
    y = df['Target'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)

    models = [
        # Baseline single estimator
        (DecisionTreeClassifier(random_state=42), "Single Decision Tree"),
        # Bagging architectures
        (BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=20, random_state=42), "Bagging (DecisionTrees)"),
        (RandomForestClassifier(n_estimators=20, random_state=42), "Random Forest (Bagging)"),
        # Boosting architectures
        (AdaBoostClassifier(n_estimators=20, random_state=42), "AdaBoost (Boosting)"),
        (GradientBoostingClassifier(n_estimators=20, random_state=42), "Gradient Boosting")
    ]

    results = []
    print("\nEvaluating Ensemble Architectures...")
    for model, name in models:
        metrics = evaluate_model(model, name, X_train, X_test, y_train, y_test)
        results.append(metrics)

    res_df = pd.DataFrame(results)
    print("\n--- Performance Comparison Matrix ---")
    print(res_df.to_string(index=False))

    print("\nExperiment 16 executed successfully!")

if __name__ == "__main__":
    main()
