# Lab 19 — UMAP Dimensionality Reduction (vs PCA)

⬅️ [Lab 18](Lab-18_PCA-Large-Dataset.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 20](Lab-20_Reinforcement-Learning-Q-Learning.md) ➡️

> **Ek line me:** Bade digits dataset (1797 × 64) ko **UMAP** aur **PCA** dono se 2D me laao aur side-by-side plot karke compare karo — UMAP me 10 digits alag-alag clusters me dikhte hain, PCA me overlap.

| Dataset | Pehle | Baad me | Analysis |
|---|---|---|---|
| `load_digits()` | (1797, 64) | UMAP (1797, 2), PCA (1797, 2) | UMAP clusters saaf alag; PCA me digits mix |

> **Source note:** Lab record PDF me nahi hai; repo ke `Experiment-19` ka logic hai (scale → UMAP → PCA → side-by-side plot). Repo me chhote CSV ko noise se bada kiya tha; yahan `load_digits()` asli bada dataset hai.
> **Install:** `pip install umap-learn` (import ka naam `umap` hai).

## 1. Program kya karta hai aur kaise

1. **Load:** `digits = load_digits()` → `X`, `y` (digit 0–9).
2. **Standardize:** `StandardScaler().fit_transform(X)`.
3. **UMAP:** `umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)` → `fit_transform` → (1797, 2).
   - Idea: high-dimension me har point ke **paas wale neighbours ka graph** banao → 2D me aisa layout dhundo jisme wahi neighbours paas rahein.
4. **PCA (comparison):** `PCA(n_components=2).fit_transform(X_scaled)` → (1797, 2).
5. **Plot:** `plt.subplot(1, 2, 1)` me UMAP, `plt.subplot(1, 2, 2)` me PCA — dono `plt.scatter(..., c=y, cmap='Spectral')` → `plt.show()`.

| Parameter | Matlab | Chhota karo toh | Bada karo toh |
|---|---|---|---|
| `n_neighbors` | kitne paas wale points dekhe | local detail | global (bada) picture |
| `min_dist` | 2D me points kitne paas pack ho | tight clusters | faile hue points |
| `n_components` | output dimensions | — | — |

**PCA vs UMAP:**

| | PCA | UMAP |
|---|---|---|
| Type | linear (seedhi directions) | non-linear (manifold) |
| Kya bachata hai | global variance | local neighbourhood |
| Speed | bahut fast | thoda slow |
| Digits result | clusters overlap | 10 clusters saaf |

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `load_digits()` | scikit-learn | bada data UMAP ke liye | 2 |
| 2 | `.data / .target / .feature_names / .target_names` | scikit-learn | X, y (y se colour) | 7 |
| 3 | `StandardScaler()` | scikit-learn | UMAP / PCA se pehle scaling | 6 |
| 4 | `.fit_transform(X)` | scikit-learn | scale + UMAP + PCA | 7 |
| 5 | `umap.UMAP()` | UMAP | `n_neighbors=15, min_dist=0.1, n_components=2` | 1 |
| 6 | `PCA()` | scikit-learn | `n_components=2` — UMAP se compare | 3 |
| 7 | `plt.subplot()` | Matplotlib | `(1, 2, 1)` UMAP aur `(1, 2, 2)` PCA side-by-side | 1 |
| 8 | `plt.scatter()` | Matplotlib | UMAP 2D aur PCA 2D points (`c=y`) | 7 |
| 9 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `X.shape / X_umap.shape print` — size dekhne ke liye
- `plt.figure(figsize=), plt.title()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Matplotlib | `import matplotlib.pyplot as plt` | 2 subplots side-by-side |
| UMAP | `import umap` (`pip install umap-learn`) | non-linear reduction |
| scikit-learn | `from sklearn.datasets import load_digits`<br>`from sklearn.preprocessing import StandardScaler`<br>`from sklearn.decomposition import PCA` | data, scaling, PCA comparison |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["digits = load_digits()<br/>X : (1797, 64), y = digit 0-9"]:::load
    L --> SC["X_scaled = StandardScaler().fit_transform(X)"]:::prep
    SC --> U["reducer = umap.UMAP(n_neighbors=15, min_dist=0.1,<br/>n_components=2, random_state=42)"]:::model
    U --> UF["X_umap = reducer.fit_transform(X_scaled)<br/>neighbour graph banao, 2D me optimize<br/>(1797, 2)"]:::model
    SC --> P["pca = PCA(n_components=2)<br/>X_pca = pca.fit_transform(X_scaled)<br/>(1797, 2)"]:::model
    UF --> S1["plt.subplot(1, 2, 1)<br/>plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y)<br/>UMAP"]:::plot
    P --> S2["plt.subplot(1, 2, 2)<br/>plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y)<br/>PCA"]:::plot
    S1 & S2 --> SH["plt.show()"]:::plot
    SH --> AN{"Analysis<br/>UMAP: 10 alag clusters<br/>PCA: digits overlap"}
    AN --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **UMAP = PCA jaisa hi code** — bas `PCA(n_components=2)` ki jagah `umap.UMAP(n_components=2, ...)`. Dono `fit_transform`.
- `plt.subplot(rows, cols, index)` → `(1, 2, 1)` = 1 row, 2 columns, pehla plot.
- `c=y, cmap='Spectral'` → har digit alag colour (Lab 1 / 15 wali trick).
- `random_state` dene pe UMAP ek warning deta hai ("n_jobs overridden") — ignore karo, error nahi hai.
- Viva: **PCA = linear, global; UMAP = non-linear, local structure** — isliye clusters UMAP me zyada saaf.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import matplotlib.pyplot as plt
import umap                                   # pip install umap-learn
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Large dataset load (1797 x 64)
digits = load_digits()
X = digits.data
y = digits.target
print("Original shape:", X.shape)

# Step 2: Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: UMAP (non-linear) -> 2D
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
X_umap = reducer.fit_transform(X_scaled)
print("UMAP output shape:", X_umap.shape)

# Step 4: PCA (linear) -> 2D, comparison ke liye
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("PCA output shape:", X_pca.shape)

# Step 5: Side-by-side comparison plot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y, cmap='Spectral', s=5)
plt.title("UMAP 2D (Non-linear)")

plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='Spectral', s=5)
plt.title("PCA 2D (Linear)")
plt.show()
```
</details>

---
⬅️ [Lab 18](Lab-18_PCA-Large-Dataset.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 20](Lab-20_Reinforcement-Learning-Q-Learning.md) ➡️
