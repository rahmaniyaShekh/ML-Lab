# Experiment 03: DataFrame Operations, Data Preprocessing, and Train-Test Splitting

## Objective
Create a DataFrame with at least 5 observations and perform:
a. Retrieve a specific column.
b. Summarize the DataFrame and observe descriptive statistics.
c. Calculate and print the mean and standard deviation.
d. Perform data preprocessing: duplicate removal, missing value imputation, standardization, normalization, and class distribution check.
e. Split the preprocessed dataset into $X_{train}$, $X_{test}$, $Y_{train}$, and $Y_{test}$.

## Algorithm & Preprocessing Techniques
1. **Duplicate Removal**: Eliminates identical rows to avoid sample bias.
2. **Missing Value Imputation**: Replaces missing values (`NaN`) using numerical median strategy.
3. **Standardization (Z-Score)**: $z = \frac{x - \mu}{\sigma}$, transforming features to zero mean and unit variance.
4. **Normalization (Min-Max)**: $x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$, scaling feature values into $[0, 1]$.
5. **Stratified Splitting**: Ensures train and test splits retain proportional target label distributions.

## How to Run
```bash
python experiment_03.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Scaling Comparison Boxplots](./scaling_comparison.png)
