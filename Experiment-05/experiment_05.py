"""
Experiment 05: Build an Artificial Neural Network by implementing the Backpropagation algorithm.
"""

import os
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

# Sigmoid Activation and Derivative
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1.0 - s)

class NeuralNetworkFromScratch:
    def __init__(self, input_size, hidden_size, output_size, lr=0.1):
        self.lr = lr
        np.random.seed(42)
        # Weight & bias initialization
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, X, y, output):
        m = X.shape[0]
        y = y.reshape(-1, 1)

        # Output layer error & delta
        dz2 = output - y
        dW2 = (1 / m) * np.dot(self.a1.T, dz2)
        db2 = (1 / m) * np.sum(dz2, axis=0, keepdims=True)

        # Hidden layer error & delta
        dz1 = np.dot(dz2, self.W2.T) * sigmoid_derivative(self.z1)
        dW1 = (1 / m) * np.dot(X.T, dz1)
        db1 = (1 / m) * np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent update
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def fit(self, X, y, epochs=1000):
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output)
            if (epoch + 1) % 200 == 0:
                loss = np.mean(-y * np.log(output + 1e-8) - (1 - y) * np.log(1 - output + 1e-8))
                print(f"Epoch {epoch+1:4d} | Binary Cross-Entropy Loss: {loss:.5f}")

    def predict(self, X):
        probs = self.forward(X)
        return (probs >= 0.5).astype(int).ravel()

def main():
    print("="*60)
    print("EXPERIMENT 05: ARTIFICIAL NEURAL NETWORK WITH BACKPROPAGATION")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    X = df[['Feature1', 'Feature2']].values
    y = df['Target'].values

    print("\n--- Training Custom ANN with Backpropagation ---")
    ann = NeuralNetworkFromScratch(input_size=2, hidden_size=4, output_size=1, lr=0.5)
    ann.fit(X, y, epochs=1000)

    preds = ann.predict(X)
    acc = np.mean(preds == y) * 100
    print(f"\nCustom ANN Classification Accuracy: {acc:.2f}%")

    print("\n--- Scikit-Learn MLPClassifier Verification ---")
    mlp = MLPClassifier(hidden_layer_sizes=(4,), activation='logistic', max_iter=1000, random_state=42)
    mlp.fit(X, y)
    mlp_acc = mlp.score(X, y) * 100
    print(f"Scikit-Learn MLP Accuracy: {mlp_acc:.2f}%")

    print("\nExperiment 05 executed successfully!")

if __name__ == "__main__":
    main()
