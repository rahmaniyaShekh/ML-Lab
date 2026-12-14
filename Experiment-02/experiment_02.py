"""
Experiment 02: WAP to take input of a dataset. Split the independent and dependent variables to X and Y.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

def main():
    print("="*60)
    print("EXPERIMENT 02: SPLITTING INDEPENDENT (X) AND DEPENDENT (Y) VARIABLES")
    print("="*60)
    
    # Load dataset
    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)
    
    print("\nOriginal Dataset Preview:")
    print(df)
    
    # Separate Independent variables (X) and Dependent variable (Y)
    X = df.drop(columns=['Approved'])  # Independent variables
    Y = df['Approved']                # Dependent variable (Target)
    
    print("\n--- Independent Variables (X Matrix) ---")
    print("Shape of X:", X.shape)
    print(X)
    
    print("\n--- Dependent Variable (Y Vector) ---")
    print("Shape of Y:", Y.shape)
    print(Y)
    
    # Generate Visualizations
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    df['Approved'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'], edgecolor='black')
    plt.title("Target Variable (Y: Approved) Distribution")
    plt.xlabel("Approved Status")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    
    plt.subplot(1, 2, 2)
    plt.scatter(df['Income'], df['CreditScore'], c=df['Approved'], cmap='coolwarm', s=80, edgecolor='k')
    plt.title("Income vs CreditScore by Target")
    plt.xlabel("Income")
    plt.ylabel("CreditScore")
    
    plot_path = os.path.join(os.path.dirname(__file__), "feature_target_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nPlot saved successfully to {plot_path}")
    
    print("\nExperiment 02 executed successfully!")

if __name__ == "__main__":
    main()
