"""
Experiment 02: WAP to take input of a dataset. Split the independent and dependent variables to X and Y.
"""

import os
import pandas as pd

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
    
    print("\nExperiment 02 executed successfully!")

if __name__ == "__main__":
    main()
