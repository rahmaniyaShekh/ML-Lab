# Experiment 05: Artificial Neural Network with Backpropagation

## Objective
Build an Artificial Neural Network (ANN) architecture from scratch implementing the Backpropagation algorithm to train weights on a non-linear dataset.

## Mathematical Formulation

### 1. Forward Propagation
Hidden layer activation:
$$ \mathbf{z}^{(1)} = \mathbf{X} \mathbf{W}^{(1)} + \mathbf{b}^{(1)} $$
$$ \mathbf{a}^{(1)} = \sigma(\mathbf{z}^{(1)}) $$

Output layer activation:
$$ \mathbf{z}^{(2)} = \mathbf{a}^{(1)} \mathbf{W}^{(2)} + \mathbf{b}^{(2)} $$
$$ \mathbf{\hat{y}} = \mathbf{a}^{(2)} = \sigma(\mathbf{z}^{(2)}) $$

### 2. Loss Function (Binary Cross-Entropy)
$$ \mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right] $$

### 3. Backpropagation Gradient Computation
Output error:
$$ \delta^{(2)} = \mathbf{a}^{(2)} - \mathbf{y} $$
$$ \frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(2)}} = \frac{1}{m} (\mathbf{a}^{(1)})^T \delta^{(2)} $$

Hidden layer error:
$$ \delta^{(1)} = (\delta^{(2)} (\mathbf{W}^{(2)})^T) \odot \sigma'(\mathbf{z}^{(1)}) $$
$$ \frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(1)}} = \frac{1}{m} \mathbf{X}^T \delta^{(1)} $$

## How to Run
```bash
python experiment_05.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![ANN Loss Convergence](./ann_loss_plot.png)
