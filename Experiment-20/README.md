# Experiment 20: Reinforcement Learning (Q-Learning Algorithm)

## Objective
Implement Model-Free Reinforcement Learning using the Q-Learning algorithm on a GridWorld environment, optimize state-action policy via Bellman updates, and evaluate agent goal reach accuracy and reward convergence.

## Mathematical Formulation

### 1. Bellman Optimality Equation for $Q^*(s, a)$
The optimal action-value function satisfies:
$$ Q^*(s, a) = \mathbb{E} \left[ R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \;\middle|\; S_t = s, A_t = a \right] $$

### 2. Temporal Difference (TD) Q-Learning Update Rule
Given sample transition $(s, a, r, s')$:
$$ Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right] $$
where:
- $\alpha \in (0, 1]$ is the learning rate.
- $\gamma \in [0, 1)$ is the discount factor for future rewards.
- $r + \gamma \max_{a'} Q(s', a') - Q(s, a)$ is the Temporal Difference (TD) error.

## How to Run
```bash
python experiment_20.py
```

## Output & Visualization
See [OUTPUT.md](./OUTPUT.md) for the full execution output.

![Q-Learning Convergence Plot](./rl_training_plot.png)
