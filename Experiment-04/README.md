# Experiment 04: Perceptron Algorithm for Learning Tasks

## Objective
Implement the single-layer Perceptron classification algorithm from scratch and evaluate its performance on binary logic gates (AND gate) and a 2D numerical dataset.

## Mathematical Formulation
The Perceptron computes a linear combination of input features $x$ with weights $w$ and bias $b$:
$$ z = \mathbf{w}^T \mathbf{x} + b $$

The step activation function determines the output class $\hat{y}$:
$$ \hat{y} = \begin{cases} 1 & \text{if } z \ge 0 \\ 0 & \text{if } z < 0 \end{cases} $$

Weight updates follow the delta learning rule:
$$ w_i \leftarrow w_i + \eta (y - \hat{y}) x_i $$
$$ b \leftarrow b + \eta (y - \hat{y}) $$
where $\eta$ is the learning rate.

## How to Run
```bash
python experiment_04.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Perceptron Decision Boundary](./perceptron_boundary.png)
