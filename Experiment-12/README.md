# Experiment 12: Naive Bayesian Classifier

## Objective
Implement the Gaussian Naive Bayes probabilistic classification model and evaluate performance metrics (Accuracy, Precision, Recall, and F1-Score).

## Mathematical Formulation
Based on Bayes' Theorem with conditional independence assumption between feature variables $x_1, x_2, \dots, x_n$:

$$ P(y \mid x_1, \dots, x_n) = \frac{P(y) \prod_{i=1}^{n} P(x_i \mid y)}{P(x_1, \dots, x_n)} $$

The predicted class $\hat{y}$ is selected via Maximum A Posteriori (MAP):
$$ \hat{y} = \arg\max_y P(y) \prod_{i=1}^{n} P(x_i \mid y) $$

For continuous attributes, likelihood $P(x_i \mid y)$ is modeled using a Gaussian distribution:
$$ P(x_i \mid y) = \frac{1}{\sqrt{2\pi\sigma_y^2}} \exp\left( -\frac{(x_i - \mu_y)^2}{2\sigma_y^2} \right) $$

## How to Run
```bash
python experiment_12.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Gaussian Naive Bayes Feature Density](./naive_bayes_plot.png)
