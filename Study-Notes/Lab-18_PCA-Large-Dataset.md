# Lab 18 — PCA on a Large Dataset (+ analysis)

⬅️ [Lab 17](Lab-17_Text-Preprocessing-Sentiment.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) ➡️

> **Ek line me:** 1797 images × 64 pixel-features wale bade dataset pe PCA lagao, har component ka variance dekho, **95 % information ke liye kitne components** chahiye (40) nikalo, data reduce karo aur scree plot banao.

| Dataset | Pehle | Baad me | Result (is code ka run) |
|---|---|---|---|
| `load_digits()` (8×8 handwritten digit images) | (1797, 64) | (1797, 40) | 95 % variance = **40** components (64 me se) |

> **Source note:** Lab record PDF me nahi hai; repo ke `Experiment-18` ka logic hai. Repo me 10-row CSV ko noise ke saath copy karke 100 × 15 "bada" data banaya tha; yahan sklearn ka asli bada dataset `load_digits()` hai — steps bilkul same.

## 1. Program kya karta hai aur kaise

1. **Load:** `digits = load_digits()` → `X = digits.data` → shape (1797, 64).
2. **Standardize:** `StandardScaler().fit_transform(X)`.
3. **Full PCA:** `pca_full = PCA()` (n_components nahi diya → saare 64) → `pca_full.fit(X_scaled)` → `explained_variance_ratio_` = har PC ka %.
4. **Cumulative:** `np.cumsum(ratio)` → PC1, PC1+PC2, … → last = 100 %. Pehle 10 print.
5. **95 % rule:** `k = np.argmax(cum_variance >= 0.95) + 1` → **40**.
6. **Reduce:** `PCA(n_components=k).fit_transform(X_scaled)` → (1797, 40).
7. **Scree plot:** `plt.bar` (har PC ka %) + `plt.plot` (cumulative %) + 95 % line → `plt.show()`.

**Analysis (viva me bolo):** 64 → 40 features (≈ 37 % kam) aur 95 % information bachi. Shuru ke PCs zyada variance pakadte hain, baad wale bahut kam — isliye unhe chhodne se zyada nuksaan nahi.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `load_digits()` | scikit-learn | bada data PCA ke liye | 2 |
| 2 | `.data / .target / .feature_names / .target_names` | scikit-learn | `.data` = X | 7 |
| 3 | `.shape` | NumPy | (1797, 64) → (1797, 40): kitne features bache | 4 |
| 4 | `StandardScaler()` | scikit-learn | PCA se pehle scaling | 6 |
| 5 | `.fit_transform(X)` | scikit-learn | scale + PCA(k) | 7 |
| 6 | `PCA()` | scikit-learn | `PCA()` full + `PCA(n_components=k)` | 3 |
| 7 | `.fit(X, y)` | scikit-learn | `PCA()` fit → saare PCs ka variance | 9 |
| 8 | `np.cumsum()` | NumPy | cumulative variance (PC1, PC1+PC2, …) | 1 |
| 9 | `explained_variance_ratio_` | scikit-learn | har PC ka % → cumsum | 2 |
| 10 | `np.argmax()` | NumPy | `np.argmax(cum >= 0.95) + 1` → pehla k jahan 95% variance poora | 2 |
| 11 | `plt.bar()` | Matplotlib | har PC ka individual variance (scree) | 4 |
| 12 | `plt.plot()` | Matplotlib | cumulative variance curve | 6 |
| 13 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.axhline(), plt.xlabel(), plt.ylabel(), plt.title(), plt.legend()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | `cumsum`, `argmax` (95 % wala k) |
| Matplotlib | `import matplotlib.pyplot as plt` | scree (bar + line) plot |
| scikit-learn | `from sklearn.datasets import load_digits`<br>`from sklearn.preprocessing import StandardScaler`<br>`from sklearn.decomposition import PCA` | data, scaling, PCA |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["digits = load_digits()<br/>X = digits.data : (1797, 64)<br/>har image 8x8 = 64 pixel features"]:::load
    L --> SC["X_scaled = StandardScaler().fit_transform(X)"]:::prep
    SC --> PF["pca_full = PCA() : saare 64 components<br/>pca_full.fit(X_scaled)"]:::model
    PF --> VR["pca_full.explained_variance_ratio_<br/>har PC ka % variance"]:::eval
    VR --> CS["cum_variance = np.cumsum(ratio)<br/>PC1, PC1+PC2, ... aakhir me 100 %"]:::eval
    CS --> K["k = np.argmax(cum_variance >= 0.95) + 1<br/>= 40 components"]:::eval
    K --> PR["pca = PCA(n_components=k)<br/>X_reduced = pca.fit_transform(X_scaled)<br/>(1797, 64) se (1797, 40)"]:::model
    PR --> PL["Scree plot<br/>plt.bar(individual %) + plt.plot(cumulative %)<br/>+ 95 % line, plt.show()"]:::plot
    PL --> AN{"Analysis<br/>64 se 40 features,<br/>95 % info bachi"}
    AN --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- `cum_variance >= 0.95` → True/False array; `np.argmax` **pehle True ka index** deta hai; **+1** kyunki index 0 se, PC count 1 se.
- **Shortcut (viva):** `PCA(n_components=0.95)` khud hi 95 % wale components chun leta hai.
- `PCA()` + `fit` = sirf **dekhna** (variance); `PCA(k)` + `fit_transform` = data **badalna**.
- Lab 14 se farq: wahan k fixed (2) tha; yahan k **data se decide** kiya (95 % rule).
- Scaling ke bina k ≈ 29 aata (pixel values ka scale alag) — scaling ke saath 40.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Large dataset load (1797 images x 64 pixel-features)
digits = load_digits()
X = digits.data
print("Original shape:", X.shape)

# Step 2: Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Full PCA (saare components) -> har PC ka variance
pca_full = PCA()
pca_full.fit(X_scaled)
cum_variance = np.cumsum(pca_full.explained_variance_ratio_)
for i in range(10):
    print("PC", i + 1, " Individual:", round(pca_full.explained_variance_ratio_[i] * 100, 2),
          "%  Cumulative:", round(cum_variance[i] * 100, 2), "%")

# Step 4: Kitne components chahiye 95% variance ke liye?
k = np.argmax(cum_variance >= 0.95) + 1
print("Components needed for 95% variance:", k, "out of", X.shape[1])

# Step 5: Sirf k components ke saath PCA -> reduced data
pca = PCA(n_components=k)
X_reduced = pca.fit_transform(X_scaled)
print("Reduced shape:", X_reduced.shape)

# Step 6: Scree + Cumulative variance plot
n = len(cum_variance)
plt.bar(range(1, n + 1), pca_full.explained_variance_ratio_ * 100, label='Individual')
plt.plot(range(1, n + 1), cum_variance * 100, 'r-', label='Cumulative')
plt.axhline(y=95, color='g', linestyle='--', label='95% line')
plt.xlabel('Principal Component')
plt.ylabel('Variance Explained (%)')
plt.title('PCA on Large Dataset (Digits)')
plt.legend()
plt.show()
```
</details>

---
⬅️ [Lab 17](Lab-17_Text-Preprocessing-Sentiment.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 19](Lab-19_UMAP-Dimensionality-Reduction.md) ➡️
