"""
Experiment 09: Write a program to demonstrate the working of the decision tree algorithm and classify a new sample.
"""

import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import OrdinalEncoder

def main():
    print("="*60)
    print("EXPERIMENT 09: DECISION TREE CLASSIFICATION & INFERENCE")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nTraining Dataset:")
    print(df)

    feature_cols = ['Outlook', 'Temperature', 'Humidity', 'Windy']
    X_raw = df[feature_cols]
    y_raw = df['PlayTennis']

    # Ordinal Encoding for categorical features
    encoder = OrdinalEncoder()
    X_encoded = encoder.fit_transform(X_raw)

    # Train Decision Tree
    dt_clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
    dt_clf.fit(X_encoded, y_raw)

    print("\n--- Learned Decision Tree Structure ---")
    tree_rules = export_text(dt_clf, feature_names=feature_cols)
    print(tree_rules)

    # Classify a New Unseen Sample
    new_sample = pd.DataFrame([{
        'Outlook': 'Sunny',
        'Temperature': 'Cool',
        'Humidity': 'High',
        'Windy': False
    }])

    new_sample_encoded = encoder.transform(new_sample)
    predicted_class = dt_clf.predict(new_sample_encoded)[0]

    print("\n--- New Sample Inference ---")
    print("New Sample Features:")
    print(new_sample.to_string(index=False))
    print(f"\nPredicted Classification ('PlayTennis'): => {predicted_class}")

    print("\nExperiment 09 executed successfully!")

if __name__ == "__main__":
    main()
