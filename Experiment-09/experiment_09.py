"""
Experiment 09: Write a program to demonstrate the working of the decision tree algorithm and classify a new sample.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.preprocessing import OrdinalEncoder


def main():
    print("=" * 60)
    print("EXPERIMENT 09: DECISION TREE CLASSIFICATION & INFERENCE")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nTraining Dataset:")
    print(df)

    feature_cols = ["Outlook", "Temperature", "Humidity", "Windy"]
    X_raw = df[feature_cols]
    y_raw = df["PlayTennis"]

    encoder = OrdinalEncoder()
    X_encoded = encoder.fit_transform(X_raw)

    dt_clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
    dt_clf.fit(X_encoded, y_raw)

    print("\n--- Learned Decision Tree Structure ---")
    tree_rules = export_text(dt_clf, feature_names=feature_cols)
    print(tree_rules)

    # Plot Decision Tree Diagram
    plt.figure(figsize=(10, 6))
    plot_tree(
        dt_clf,
        feature_names=feature_cols,
        class_names=dt_clf.classes_,
        filled=True,
        rounded=True,
    )
    plt.title("Learned Decision Tree Visualization")

    plot_path = os.path.join(os.path.dirname(__file__), "decision_tree_diagram.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Decision tree diagram saved successfully to {plot_path}")

    # Classify a New Unseen Sample
    new_sample = pd.DataFrame(
        [
            {
                "Outlook": "Sunny",
                "Temperature": "Cool",
                "Humidity": "High",
                "Windy": False,
            }
        ]
    )

    new_sample_encoded = encoder.transform(new_sample)
    predicted_class = dt_clf.predict(new_sample_encoded)[0]

    print("\n--- New Sample Inference ---")
    print("New Sample Features:")
    print(new_sample.to_string(index=False))
    print(f"\nPredicted Classification ('PlayTennis'): => {predicted_class}")

    print("\nExperiment 09 executed successfully!")


if __name__ == "__main__":
    main()
