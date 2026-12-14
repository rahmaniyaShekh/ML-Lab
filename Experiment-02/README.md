# Experiment 02: Splitting Independent ($X$) and Dependent ($Y$) Variables

## Objective
Write a Python program to load a dataset, inspect its features, and separate the independent feature matrix ($X$) from the dependent target vector ($Y$).

## Mathematical & Conceptual Explanation
In machine learning:
- **Independent Variables ($X$)**: Predictors or input attributes $X \in \mathbb{R}^{n \times d}$ where $n$ is the number of samples and $d$ is the number of features.
- **Dependent Variable ($Y$)**: Target variable or output class $Y \in \mathbb{R}^n$ that the model seeks to predict based on $X$.

## File Description
- `dataset.csv`: Contains loan applicant attributes (`Age`, `Experience`, `Income`, `CreditScore`) as independent features and `Approved` (binary) as the target variable.
- `experiment_02.py`: Script using Pandas to isolate $X$ (`df.drop(columns=['Approved'])`) and $Y$ (`df['Approved']`).

## How to Run
```bash
python experiment_02.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Feature and Target Distribution](./feature_target_plot.png)
