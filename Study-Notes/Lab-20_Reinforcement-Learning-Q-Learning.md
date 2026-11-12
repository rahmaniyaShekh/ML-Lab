# Lab 20 — Reinforcement Learning: Q-Learning (GridWorld)

⬅️ [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md)

> **Ek line me:** 4×4 grid me ek agent ko start (0) se goal (15) tak pahunchna seekhna hai, gaddhon (5, 7) se bachte hue — **Q-Learning** se; accuracy = kitne % episodes me goal mila.

```
 0   1   2   3          S = start (0)
 4  [5]  6  [7]         [5], [7] = pits  → reward −50, episode khatam
 8   9  10  11          [15] = goal      → reward +100, episode khatam
12  13  14 [15]         baaki har step   → reward −1 (jaldi pahuncho)
Actions: 0 = Up, 1 = Right, 2 = Down, 3 = Left
```

| Hyperparameter | Value | Matlab |
|---|---|---|
| α (alpha) | 0.1 | learning rate — naya experience kitna maano |
| γ (gamma) | 0.95 | discount — future reward ki value |
| ε (epsilon) | 0.2 | 20 % baar random action (explore) |
| episodes | 500 | kitni baar game khela |

> **Source note:** Lab record PDF me nahi hai; repo ke `Experiment-20` ka logic hai. Repo me environment ek `GridEnvironment` class me tha; yahan wahi kaam ek simple `step()` function se (likhna easy). Repo ka `dataset.csv` sirf print hota tha, use nahi — isliye hataya.

## 1. Program kya karta hai aur kaise

1. **Environment — `step(state, action)`:** `row, col = divmod(state, 4)` → action ke hisaab se row/col badlo (deewar se bahar nahi: `max(0, …)`, `min(3, …)`) → `new_state = row * 4 + col` → reward + done return.
2. **Q-table:** `Q = np.zeros((16, 4))` → har (state, action) ki "kitna achha" value, shuru me 0.
3. **Training — 500 episodes**, har episode me jab tak `done` nahi:
   - **ε-greedy:** `np.random.rand() < epsilon` → `np.random.choice(4)` (explore), warna `np.argmax(Q[state])` (exploit).
   - `next_state, reward, done = step(state, action)`.
   - **Q-learning update (Bellman):**
     `target = reward + γ · max(Q[next_state])` (done ho toh sirf reward)
     `Q[s, a] = Q[s, a] + α · (target − Q[s, a])`
   - `state = next_state`, `total += reward`.
   - Episode khatam → reward list me; goal pe khatam hua toh `successes += 1`.
4. **Performance:** `accuracy = successes / episodes * 100` (~80–90 %, har run alag), `np.mean(rewards[-50:])`, Q-table print.
5. **Plot:** `plt.plot(rewards)` → shuru me reward kam/negative, baad me ~+95 ke paas → agent seekh gaya.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `np.zeros()` | NumPy | Q-table (16 states × 4 actions) sab 0 se shuru | 1 |
| 2 | `np.random.rand()` | NumPy | `< epsilon` ho toh explore (random action) | 1 |
| 3 | `np.random.choice()` | NumPy | random action (0–3) chunna | 1 |
| 4 | `np.argmax()` | NumPy | `np.argmax(Q[state])` → best action (exploit) | 2 |
| 5 | `np.min() / np.max()` | NumPy | `np.max(Q[next_state])` → agle state ka best future value | 5 |
| 6 | `np.mean()` | NumPy | last 50 episodes ka average reward | 4 |
| 7 | `plt.plot()` | Matplotlib | episode vs reward (learning curve) | 6 |
| 8 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.xlabel(), plt.ylabel(), plt.title()` — sirf sajawat (cosmetic)

Core Python jo yahan zaroori hain (master table me nahi): `divmod()`, `max()`, `min()`, `while` loop.

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | Q-table, random explore, argmax/max, mean |
| Matplotlib | `import matplotlib.pyplot as plt` | reward vs episode curve |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> ENV["Environment define<br/>4x4 grid, start 0, goal 15 (+100),<br/>pits 5, 7 (-50), har step -1<br/>step(state, action) returns new_state, reward, done"]:::load
    ENV --> HP["Hyperparameters<br/>alpha = 0.1, gamma = 0.95,<br/>epsilon = 0.2, episodes = 500"]:::prep
    HP --> Q0["Q = np.zeros((16, 4))<br/>Q-table: 16 states x 4 actions"]:::prep
    Q0 --> EP
    subgraph TR["for ep in range(500) - har episode"]
        EP["state = 0, done = False, total = 0"]:::model --> EG{"np.random.rand()<br/>epsilon se kam?"}
        EG -->|"Haan : explore"| RA["action = np.random.choice(4)"]:::model
        EG -->|"Nahi : exploit"| BA["action = np.argmax(Q[state])"]:::model
        RA & BA --> ST["next_state, reward, done = step(state, action)"]:::model
        ST --> UP["Q update - Bellman<br/>target = reward + gamma * np.max(Q[next_state])<br/>Q[s, a] += alpha * (target - Q[s, a])<br/>state = next_state"]:::model
        UP --> DN{"done?"}
        DN -->|"Nahi"| EG
        DN -->|"Haan"| RC["rewards.append(total)<br/>goal mila toh successes += 1"]:::eval
        RC -->|"agla episode"| EP
    end
    RC -->|"500 episodes ke baad"| ACC["Accuracy = successes / episodes * 100<br/>avg reward = np.mean(rewards[-50:])<br/>Q-table print"]:::eval
    ACC --> PL["plt.plot(rewards) : learning curve<br/>plt.show()"]:::plot
    PL --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Q-learning update ka mantra:** "naya = purana + α × (target − purana)", target = "abhi ka reward + γ × agle state ka best Q".
- **Explore vs Exploit:** ε = 0.2 → 20 % random (nayi cheez try), 80 % best known.
- `done` hone par future ka hissa **0** (game khatam, aage kuch nahi).
- `divmod(state, 4)` → (row, col); wapas: `row * 4 + col`.
- Accuracy 100 % nahi aati kyunki training me 20 % random moves gaddhe me gira dete hain. Har run alag — fix karna ho toh shuru me `np.random.seed(42)`.
- Viva: RL me **dataset nahi, environment** hota hai — agent khud try karke reward se seekhta hai.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
import matplotlib.pyplot as plt

# Environment: 4x4 GridWorld, states 0..15
#  0  1  2  3
#  4 [5] 6 [7]      5, 7 = pits (gaddhe)  -> reward -50, episode khatam
#  8  9 10 11
# 12 13 14 [15]     15 = goal             -> reward +100, episode khatam
n_states, n_actions = 16, 4             # actions: 0=Up 1=Right 2=Down 3=Left
goal, pits = 15, [5, 7]

def step(state, action):
    row, col = divmod(state, 4)
    if action == 0:
        row = max(0, row - 1)
    elif action == 1:
        col = min(3, col + 1)
    elif action == 2:
        row = min(3, row + 1)
    else:
        col = max(0, col - 1)
    new_state = row * 4 + col
    if new_state == goal:
        return new_state, 100, True
    if new_state in pits:
        return new_state, -50, True
    return new_state, -1, False         # har step ki chhoti penalty

# Hyperparameters
alpha, gamma, epsilon, episodes = 0.1, 0.95, 0.2, 500
Q = np.zeros((n_states, n_actions))     # Q-table: 16 x 4, sab 0

rewards = []
successes = 0
for ep in range(episodes):
    state, done, total = 0, False, 0
    while not done:
        # Epsilon-greedy: kabhi random (explore), warna best (exploit)
        if np.random.rand() < epsilon:
            action = np.random.choice(n_actions)
        else:
            action = np.argmax(Q[state])
        next_state, reward, done = step(state, action)
        # Q-learning (Bellman) update
        target = reward + (0 if done else gamma * np.max(Q[next_state]))
        Q[state, action] = Q[state, action] + alpha * (target - Q[state, action])
        state = next_state
        total = total + reward
    rewards.append(total)
    if state == goal:
        successes = successes + 1

# Accuracy / performance
print("Success Rate (Accuracy):", successes / episodes * 100, "%")
print("Average reward (last 50 episodes):", np.mean(rewards[-50:]))
print("Learned Q-table:")
print(Q)

# Reward vs episode plot (learning curve)
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-Learning Training Curve")
plt.show()
```
</details>

---
⬅️ [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md)
