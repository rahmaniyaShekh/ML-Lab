"""
Experiment 03: Comprehensive Data Preprocessing, Dataframe Operations, and Train-Test Split
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

def main():
    print("="*60)
    print("EXPERIMENT 03: DATAFRAME OPERATIONS & PREPROCESSING PIPELINE")
    print("="*60)
    
    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)
    
    # (a) Retrieve a particular column
    print("\n--- (a) Retrieving Column 'Height' ---")
    print(df['Height'])
    
    # (b) Summarize DataFrame
    print("\n--- (b) DataFrame Summary & Statistics ---")
    print(df.describe(include='all'))
    
    # (c) Observe mean and standard deviation
    print("\n--- (c) Mean & Standard Deviation of Numerical Features ---")
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        print(f"Feature: {col:10s} | Mean: {df[col].mean():8.2f} | Std Dev: {df[col].std():8.2f}")
        
    # (d) Data Preprocessing
    print("\n--- (d) Data Preprocessing ---")
    
    # i. Remove Duplicates
    print(f"Initial row count: {len(df)}")
    df_clean = df.drop_duplicates().copy()
    print(f"Row count after removing duplicates: {len(df_clean)}")
    
    # ii. Check & Impute Missing Values
    print("\nMissing values before imputation:")
    print(df_clean.isnull().sum())
    
    for col in num_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"Imputed missing values in '{col}' with median value: {median_val}")
            
    # iii. Standardization (Z-score scaling: mean=0, std=1)
    scaler_std = StandardScaler()
    df_standardized = df_clean.copy()
    df_standardized[num_cols] = scaler_std.fit_transform(df_clean[num_cols])
    print("\nStandardized Numerical Features (Z-score mean=0, std=1 preview):")
    print(df_standardized[num_cols].head(3))
    
    # iv. Normalization (Min-Max scaling: [0, 1])
    scaler_minmax = MinMaxScaler()
    df_normalized = df_clean.copy()
    df_normalized[num_cols] = scaler_minmax.fit_transform(df_clean[num_cols])
    print("\nNormalized Numerical Features (Min-Max [0, 1] preview):")
    print(df_normalized[num_cols].head(3))
    
    # v. Data Balancing Check
    print("\nTarget Class Distribution ('Category'):")
    print(df_clean['Category'].value_counts())
    
    # (e) Split into Training and Testing sets
    print("\n--- (e) Train-Test Dataset Splitting ---")
    X = df_clean.drop(columns=['Category'])
    Y = df_clean['Category']
    
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, random_state=42, stratify=Y
    )
    
    print(f"X_train shape: {X_train.shape}, Y_train shape: {Y_train.shape}")
    print(f"X_test shape:  {X_test.shape}, Y_test shape:  {Y_test.shape}")
    
    print("\nExperiment 03 executed successfully!")

if __name__ == "__main__":
    main()
