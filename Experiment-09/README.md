# Experiment 09: Decision Tree Classifier & Sample Inference

## Objective
Demonstrate the construction of a Decision Tree model using Information Gain / Entropy, output the tree structure rules, and apply the tree to classify a new unseen test sample.

## Mathematical Formulation

### 1. Entropy
For a target label $S$ with probabilities $p_i$ for class $i$:
$$ H(S) = -\sum_{i=1}^{k} p_i \log_2(p_i) $$

### 2. Information Gain
The reduction in entropy achieved by partitioning samples on attribute $A$:
$$ \text{Gain}(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v) $$

## How to Run
```bash
python experiment_09.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Decision Tree Diagram](./decision_tree_diagram.png)
