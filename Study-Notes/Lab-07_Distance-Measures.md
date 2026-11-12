# Lab 07 — Distance Measures in N-Dimensional Feature Space

⬅️ [Lab 6](Lab-06_Simple-Linear-Regression.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 8](Lab-08_Logistic-Regression.md) ➡️

> **Ek line me:** IRIS ke 150 points (har point 4 features = 4-D) me se user 2 points chunta hai; menu se 6 tarah ki distance nikalo — sab NumPy formulas se.

| Dataset | Points | Example (index 0 aur 1) |
|---|---|---|
| `load_iris()` → `iris.data` (150 × 4) | P = X[i1], Q = X[i2] | P = [5.1 3.5 1.4 0.2], Q = [4.9 3.0 1.4 0.2] |

## 1. Program kya karta hai aur kaise

1. **6 functions define karo** (har ek `p - q` pe based):

| Distance | Formula | NumPy code | P0–P1 answer |
|---|---|---|---|
| Euclidean | √Σ(p − q)² | `np.sqrt(np.sum((p - q) ** 2))` | 0.5385 |
| Manhattan | Σ\|p − q\| | `np.sum(np.abs(p - q))` | 0.70 |
| Minkowski (r = 3) | (Σ\|p − q\|ʳ)^(1/r) | `np.sum(np.abs(p - q) ** r) ** (1 / r)` | 0.5104 |
| Chebyshev | max\|p − q\| | `np.max(np.abs(p - q))` | 0.50 |
| Squared Euclidean | Σ(p − q)² | `np.sum((p - q) ** 2)` | 0.29 |
| Cosine | 1 − (p·q) / (‖p‖‖q‖) | `1 - np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))` | 0.00142 |

2. **Data:** `iris = load_iris()` → `X = iris.data`; samples/features count + feature names + pehle 10 points print.
3. **Input:** `int(input())` se 2 indices (0–149) → galat ho toh `exit()`.
4. `P = X[i1]`, `Q = X[i2]`, `P - Q` print.
5. **Menu loop (`while True`):** choice 1–6 → woh distance, 7 → sab, 8 → `break`, warna "Invalid".

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `np.sqrt()` | NumPy | Euclidean = √Σ(p − q)² | 1 |
| 2 | `np.sum()` | NumPy | distance formulas me Σ | 2 |
| 3 | `np.abs()` | NumPy | Manhattan / Minkowski / Chebyshev me \|p − q\| | 2 |
| 4 | `np.min() / np.max()` | NumPy | Chebyshev distance = `np.max(np.abs(p - q))` | 5 |
| 5 | `np.dot()` | NumPy | cosine ke liye p·q | 2 |
| 6 | `np.linalg.norm()` | NumPy | cosine ke denominator me ‖p‖ · ‖q‖ | 1 |
| 7 | `load_iris()` | scikit-learn | 2 points chunne ke liye data | 4 |
| 8 | `.data / .target / .feature_names / .target_names` | scikit-learn | `.data` = points, `.feature_names` print | 7 |

**Optional / skip kar sakte ho:**
- `X.shape` — dataset info print — distance ke liye zaroori nahi

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | saare distance formulas (`sqrt, sum, abs, max, dot, linalg.norm`) |
| scikit-learn | `from sklearn.datasets import load_iris` | sirf data laane ke liye |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> D["6 distance functions define<br/>sab p - q pe based"]:::model
    D --> L["iris = load_iris()<br/>X = iris.data : 150 x 4"]:::load
    L --> SH["Dataset info print<br/>samples, features, feature_names,<br/>pehle 10 points"]:::load
    SH --> IN["User input<br/>i1, i2 = int(input()) : 0 se 149"]:::io
    IN --> V{"Dono index valid?"}
    V -->|"Nahi"| X1(["Invalid : exit()"]):::io
    V -->|"Haan"| PQ["P = X[i1], Q = X[i2]<br/>P - Q print"]:::prep
    PQ --> MENU["Menu 1-8 dikhao<br/>choice = int(input())"]:::io
    MENU --> C{"choice ?"}
    C -->|"1"| D1["Euclidean<br/>np.sqrt(np.sum((p-q)**2))"]:::eval
    C -->|"2"| D2["Manhattan<br/>np.sum(np.abs(p-q))"]:::eval
    C -->|"3"| D3["Minkowski, r=3<br/>np.sum(np.abs(p-q)**r)**(1/r)"]:::eval
    C -->|"4"| D4["Chebyshev<br/>np.max(np.abs(p-q))"]:::eval
    C -->|"5"| D5["Squared Euclidean<br/>np.sum((p-q)**2)"]:::eval
    C -->|"6"| D6["Cosine<br/>1 - np.dot(p,q) / (norm(p) * norm(q))"]:::eval
    C -->|"7"| D7["Saare distances ek saath"]:::eval
    C -->|"8"| T(["Terminated : break"]):::io
    D1 & D2 & D3 & D4 & D5 & D6 & D7 -->|"menu wapas"| MENU
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Sab ka base `p - q` hai**, bas uspe kya lagate ho:
  - square → sum → sqrt = **Euclidean** · square → sum = **Squared Euclidean**
  - abs → sum = **Manhattan** · abs → max = **Chebyshev** · abs → power r → sum → power 1/r = **Minkowski**
  - Cosine alag: dot product / lengths ka product, phir 1 − usse.
- Minkowski me **r = 1 → Manhattan, r = 2 → Euclidean** (viva question).
- Cosine distance ≈ 0 → dono vectors ki **direction** same (size alag ho sakta hai).
- Menu = `while True` + `if/elif` + `break` (core Python). Input hamesha `int(input())`.
- Record ke "7. all" me Minkowski print nahi hota; yahan add kiya hai. Print formatting bhi thoda simple ki hai.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
from sklearn.datasets import load_iris

def euclidean_distance(p, q):
    return np.sqrt(np.sum((p - q) ** 2))

def manhattan_distance(p, q):
    return np.sum(np.abs(p - q))

def minkowski_distance(p, q, r=3):
    return np.sum(np.abs(p - q) ** r) ** (1 / r)

def chebyshev_distance(p, q):
    return np.max(np.abs(p - q))

def squared_euclidean_distance(p, q):
    return np.sum((p - q) ** 2)

def cosine_distance(p, q):
    dot_product = np.dot(p, q)
    magnitude_p = np.linalg.norm(p)
    magnitude_q = np.linalg.norm(q)
    if magnitude_p == 0 or magnitude_q == 0:
        return 1.0
    cosine_similarity = dot_product / (magnitude_p * magnitude_q)
    return 1 - cosine_similarity

iris = load_iris()
X = iris.data
feature_names = iris.feature_names

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
for i, name in enumerate(feature_names):
    print(f"{i + 1}. {name}")

print("First 10 sample points")
for i in range(10):
    print(i, X[i])

point1_index = int(input("Enter index of first point (0-149): "))
point2_index = int(input("Enter index of second point (0-149): "))
if point1_index < 0 or point1_index >= len(X):
    print("Invalid first point index")
    exit()
if point2_index < 0 or point2_index >= len(X):
    print("Invalid second point index")
    exit()

P = X[point1_index]
Q = X[point2_index]
print("Point P:", P)
print("Point Q:", Q)
print("Difference P-Q:", P - Q)

while True:
    print("1.Euclidean 2.Manhattan 3.Minkowski 4.Chebyshev")
    print("5.Squared Euclidean 6.Cosine 7.All 8.Exit")
    choice = int(input("Enter your choice: "))
    if choice == 1:
        print("Euclidean distance =", euclidean_distance(P, Q))
    elif choice == 2:
        print("Manhattan distance =", manhattan_distance(P, Q))
    elif choice == 3:
        print("Minkowski distance =", minkowski_distance(P, Q))
    elif choice == 4:
        print("Chebyshev distance =", chebyshev_distance(P, Q))
    elif choice == 5:
        print("Squared Euclidean =", squared_euclidean_distance(P, Q))
    elif choice == 6:
        print("Cosine distance =", cosine_distance(P, Q))
    elif choice == 7:
        print("Euclidean =", euclidean_distance(P, Q))
        print("Manhattan =", manhattan_distance(P, Q))
        print("Minkowski =", minkowski_distance(P, Q))
        print("Chebyshev =", chebyshev_distance(P, Q))
        print("Squared Euclidean =", squared_euclidean_distance(P, Q))
        print("Cosine =", cosine_distance(P, Q))
    elif choice == 8:
        print("Terminated")
        break
    else:
        print("Invalid choice: Please select 1-8")
```
</details>

---
⬅️ [Lab 6](Lab-06_Simple-Linear-Regression.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 8](Lab-08_Logistic-Regression.md) ➡️
