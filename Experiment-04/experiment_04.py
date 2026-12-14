"""
Experiment 04: Write a program to implement Perceptron for different learning tasks.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron


class CustomPerceptron:
    def __init__(self, lr=0.1, n_iters=100):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = 1 if linear_output >= 0 else 0

                update = self.lr * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0, 1, 0)


def main():
    print("=" * 60)
    print("EXPERIMENT 04: PERCEPTRON ALGORITHM IMPLEMENTATION")
    print("=" * 60)

    # 1. Custom Perceptron on Logic Gate (AND Gate)
    print("\n--- 1. Perceptron Learning AND Gate ---")
    X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_and = np.array([0, 0, 0, 1])

    p_and = CustomPerceptron(lr=0.1, n_iters=20)
    p_and.fit(X_and, y_and)
    preds_and = p_and.predict(X_and)

    print("Inputs (X):\n", X_and)
    print("Target (Y): ", y_and)
    print("Predictions:", preds_and)
    print(f"Final Weights: {p_and.weights}, Bias: {p_and.bias:.2f}")

    # 2. Perceptron on CSV Dataset
    print("\n--- 2. Perceptron Learning on CSV Dataset ---")
    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[["X1", "X2"]].values
    y = df["Label"].values

    custom_clf = CustomPerceptron(lr=0.01, n_iters=50)
    custom_clf.fit(X, y)
    custom_preds = custom_clf.predict(X)
    custom_acc = np.mean(custom_preds == y) * 100

    print(f"Custom Perceptron Accuracy: {custom_acc:.2f}%")
    print(f"Learned Weights: {custom_clf.weights}, Bias: {custom_clf.bias:.2f}")

    # Scikit-Learn Perceptron Verification
    sk_clf = Perceptron(max_iter=50, eta0=0.01, random_state=42)
    sk_clf.fit(X, y)
    sk_acc = sk_clf.score(X, y) * 100
    print(f"Scikit-Learn Perceptron Accuracy: {sk_acc:.2f}%")

    # Generate Decision Boundary Plot
    plt.figure(figsize=(6, 5))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], color="red", marker="o", s=70, label="Class 0")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], color="blue", marker="x", s=70, label="Class 1")

    x1_vals = np.linspace(np.min(X[:, 0]) - 1, np.max(X[:, 0]) + 1, 100)
    if custom_clf.weights[1] != 0:
        x2_vals = -(custom_clf.weights[0] * x1_vals + custom_clf.bias) / custom_clf.weights[1]
        plt.plot(x1_vals, x2_vals, "k--", label="Perceptron Decision Boundary")

    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.title("Perceptron Decision Boundary")
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "perceptron_boundary.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nPerceptron boundary plot saved successfully to {plot_path}")

    print("\nExperiment 04 executed successfully!")


if __name__ == "__main__":
    main()
