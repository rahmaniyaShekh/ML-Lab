"""
Experiment 20: Implement Reinforcement Learning (Q-Learning) on a dataset/environment and compute the accuracy/performance.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class GridEnvironment:
    """
    Simple 4x4 GridWorld Environment:
    Start: State 0 (top-left)
    Goal: State 15 (bottom-right)
    Pitfalls: State 5, State 7
    """
    def __init__(self):
        self.grid_size = 4
        self.n_states = 16
        self.n_actions = 4  # 0: Up, 1: Right, 2: Down, 3: Left
        self.start_state = 0
        self.goal_state = 15
        self.pit_states = [5, 7]
        self.reset()

    def reset(self):
        self.current_state = self.start_state
        return self.current_state

    def step(self, action):
        row, col = divmod(self.current_state, self.grid_size)
        
        if action == 0:   # Up
            row = max(0, row - 1)
        elif action == 1: # Right
            col = min(self.grid_size - 1, col + 1)
        elif action == 2: # Down
            row = min(self.grid_size - 1, row + 1)
        elif action == 3: # Left
            col = max(0, col - 1)

        new_state = row * self.grid_size + col
        self.current_state = new_state

        if new_state == self.goal_state:
            reward = 100.0
            done = True
        elif new_state in self.pit_states:
            reward = -50.0
            done = True
        else:
            reward = -1.0  # Step penalty
            done = False

        return new_state, reward, done

def main():
    print("="*60)
    print("EXPERIMENT 20: REINFORCEMENT LEARNING (Q-LEARNING ALGORITHM)")
    print("="*60)

    csv_path = os.path.join(os.path.dirname(__file__), "dataset.csv")
    df = pd.read_csv(csv_path)

    print("\nEnvironment Transition Rules Sample:")
    print(df)

    env = GridEnvironment()

    # Q-Learning Hyperparameters
    alpha = 0.1      # Learning rate
    gamma = 0.95     # Discount factor
    epsilon = 0.2    # Exploration rate
    episodes = 500

    Q_table = np.zeros((env.n_states, env.n_actions))

    episode_rewards = []
    successes = 0

    print(f"\n--- Training Q-Learning Agent for {episodes} Episodes ---")
    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            # Epsilon-greedy action selection
            if np.random.rand() < epsilon:
                action = np.random.choice(env.n_actions)
            else:
                action = np.argmax(Q_table[state])

            next_state, reward, done = env.step(action)
            total_reward += reward

            # Q-Table Bellman Update: Q(s,a) += alpha * [r + gamma * max_a' Q(s', a') - Q(s,a)]
            best_next_a = np.argmax(Q_table[next_state])
            td_target = reward + (0 if done else gamma * Q_table[next_state, best_next_a])
            td_error = td_target - Q_table[state, action]
            Q_table[state, action] += alpha * td_error

            state = next_state

        episode_rewards.append(total_reward)
        if state == env.goal_state:
            successes += 1

    accuracy = (successes / episodes) * 100
    print("\n--- Final Q-Learning Performance Metrics ---")
    print(f"Goal Reached Success Rate (Accuracy): {accuracy:.2f}%")
    print(f"Average Reward (Last 50 Episodes):     {np.mean(episode_rewards[-50:]):.2f}")

    # Plot Training Curve
    plt.figure(figsize=(8, 4))
    plt.plot(episode_rewards, color='tab:blue', alpha=0.6, label='Episode Total Reward')
    
    # Moving average smooth line
    window = 20
    running_avg = pd.Series(episode_rewards).rolling(window=window).mean()
    plt.plot(running_avg, color='tab:red', linewidth=2, label=f'{window}-Episode Moving Avg')

    plt.xlabel('Training Episode')
    plt.ylabel('Cumulative Reward')
    plt.title('Q-Learning Reinforcement Learning Convergence')
    plt.legend()
    plt.grid(True)

    plot_path = os.path.join(os.path.dirname(__file__), "rl_training_plot.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"\nTraining curve plot saved successfully to {plot_path}")

    print("\nExperiment 20 executed successfully!")

if __name__ == "__main__":
    main()
