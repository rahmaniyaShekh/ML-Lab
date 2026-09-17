"""
Experiment 01: Basic exercises on Python Machine Learning Packages (NumPy, Pandas, Matplotlib)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    print("="*60)
    print("EXPERIMENT 01: BASIC EXERCISES ON NUMPY, PANDAS, MATPLOTLIB")
    print("="*60)
    
    # 1. NumPy Array Manipulations
    print("\n--- 1. NumPy Demonstration ---")
    arr = np.array([12.5, 15.2, 11.8, 18.4, 10.2, 16.7, 13.1, 19.0, 14.3, 10.8])
    print(f"Original Array: {arr}")
    print(f"Mean: {np.mean(arr):.2f}, Std Dev: {np.std(arr):.2f}")
    print(f"Reshaped 2D Matrix (5x2):\n{arr.reshape(5, 2)}")
    
    # 2. Pandas DataFrame Operations
    print("\n--- 2. Pandas Demonstration ---")
    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)
    print("First 5 rows of Dataset:")
    print(df.head())
    print("\nDataFrame Info:")
    print(df.info())
    print("\nSummary Statistics:")
    print(df.describe())
    
    # 3. Matplotlib Visualizations
    print("\n--- 3. Matplotlib Demonstration ---")
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.scatter(df['Feature1'], df['Feature3'], c=df['Target'], cmap='bwr', edgecolor='k')
    plt.title("Feature1 vs Feature3 Scatter Plot")
    plt.xlabel("Feature1")
    plt.ylabel("Feature3")
    
    plt.subplot(1, 2, 2)
    plt.hist(df['Feature2'], bins=5, color='skyblue', edgecolor='black')
    plt.title("Feature2 Histogram")
    plt.xlabel("Feature2 Values")
    plt.ylabel("Frequency")
    
    plot_path = os.path.join(os.path.dirname(__file__), "plot.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved successfully to {plot_path}")
    print("\nExperiment 01 executed successfully!")

if __name__ == "__main__":
    main()
