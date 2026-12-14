"""
Experiment 10: Construct a Regression tree for cost estimation by assuming a numerical dataset.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.metrics import mean_squared_error, r2_score


def main():
    print("=" * 60)
    print("EXPERIMENT 10: REGRESSION TREE FOR COST ESTIMATION")
    print("=" * 60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nDataset Overview:")
    print(df.head())

    X = df[["SquareFeet", "Bedrooms", "AgeYears", "LocationScore"]]
    y = df["Cost"]

    regressor = DecisionTreeRegressor(max_depth=3, random_state=42)
    regressor.fit(X, y)

    y_pred = regressor.predict(X)

    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, y_pred)

    print("\n--- Regression Tree Decision Rules ---")
    print(export_text(regressor, feature_names=list(X.columns)))

    print("\n--- Model Performance Metrics ---")
    print(f"Mean Squared Error (MSE):  ${mse:,.2f}")
    print(f"Root Mean Sq Error (RMSE): ${rmse:,.2f}")
    print(f"R-squared Score (R^2):      {r2:.4f}")

    # Predict cost for a custom query sample
    sample_house = pd.DataFrame(
        [
            {
                "SquareFeet": 1750,
                "Bedrooms": 3,
                "AgeYears": 6,
                "LocationScore": 80,
            }
        ]
    )
    predicted_cost = regressor.predict(sample_house)[0]

    print("\n--- Query House Cost Estimation ---")
    print(sample_house.to_string(index=False))
    print(f"Estimated Cost: ${predicted_cost:,.2f}")

    # Plot Actual vs Estimated Cost
    plt.figure(figsize=(7, 5))
    indices = np.arange(len(y))
    plt.bar(indices - 0.2, y / 1000, width=0.4, label="Actual Cost ($k)", color="navy")
    plt.bar(
        indices + 0.2,
        y_pred / 1000,
        width=0.4,
        label="Regression Tree Prediction ($k)",
        color="orange",
    )
    plt.xlabel("Sample House Index")
    plt.ylabel("Cost (in $1,000s)")
    plt.title("Decision Tree Regressor: Actual vs Estimated Property Cost")
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "regression_tree_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nRegression tree plot saved successfully to {plot_path}")

    print("\nExperiment 10 executed successfully!")


if __name__ == "__main__":
    main()
