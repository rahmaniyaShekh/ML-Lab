# Lab 03 — Data Exploration, Preprocessing & Feature Selection (IRIS)

⬅️ [Lab 2](Lab-02_Basic-Statistics.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 5](Lab-05_ANN-Backpropagation.md) ➡️

> **Ek line me:** Part A — IRIS data ko samjho, saaf karo (duplicates, missing), scale karo, balance check karo, train/test me baanto. Part B — variance aur correlation dekh ke decide karo kaunse features rakhne hain (answer: **f1 aur f4**).

| Part | File | Columns |
|---|---|---|
| A | `iris.csv` | `sepallengthcm, sepalwidthcm, petallengthcm, petalwidthcm, species (1/2/3)` |
| B | `IRIS.csv` | `f1, f2, f3, f4, class (1/2/3)` |

## 1. Program kya karta hai aur kaise

**Part A — Exploration + Preprocessing (9 steps)**
1. **Load + dekho:** `read_csv` → `head()` (pehli 5 rows), `shape` (150, 5), `columns`, ek column `df["sepallengthcm"]`, `describe()`.
2. **Numeric columns chuno:** `df.select_dtypes(include=np.number).columns` → unka `mean()` aur `std()`.
3. **Duplicates:** `df.duplicated().sum()` → 1 mila → `drop_duplicates()` → 149 rows.
4. **Missing values:** `df.isnull().sum()` → numeric ko `fillna(mean)`, species ko `fillna(mode()[0])`. (IRIS me missing 0 hai, par code handle karne ka tareeka dikhata hai.)
5. **Standardization:** `StandardScaler().fit_transform(X)` → z = (x − μ)/σ → mean 0, std 1.
6. **Normalization:** `MinMaxScaler().fit_transform(X)` → (x − min)/(max − min) → 0 se 1.
7. **Data balancing:** `value_counts()` → 50 / 50 / 49 (balanced); `normalize=True` → proportions.
8. **Split:** `train_test_split(X, Y, test_size=0.20, random_state=42, stratify=Y)` → 119 train / 30 test.

**Part B — Feature Selection (5 steps)**
1. `describe()` → summary.
2. `df.drop(columns='class').var()` → har feature ka variance.
3. `df.corr()` → correlation matrix.
4. `var().sort_values(ascending=False)` → **f3 3.12 > f1 0.69 > f4 0.58 > f2 0.19** → f2 ka variance sabse kam → **f2 hatao**.
5. `corr.abs().unstack()` → pairs; 0.9 se upar wale sort → **f3–f4 = 0.963** (dono same info deti hain → ek hatao). Class se correlation: f4 = 0.957 > f3 = 0.949 → **f3 hatao**.

**Final features: f1 aur f4.**

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.read_csv()` | Pandas | iris.csv (Part A), IRIS.csv (Part B) | 7 |
| 2 | `df.head()` | Pandas | first 5 observations + ek column ki pehli values | 2 |
| 3 | `df.shape / df.columns` | Pandas | dataset ka size, column list; split ke baad `X_train.shape` | 1 |
| 4 | `df.describe()` | Pandas | IRIS summary (Part A + Part B) | 3 |
| 5 | `df.select_dtypes()` | Pandas | sirf numeric columns (`include=np.number`) | 1 |
| 6 | `np.number` | NumPy | `select_dtypes(include=np.number)` → sirf numeric columns | 1 |
| 7 | `df.mean()` | Pandas | har column ka mean + missing fill | 2 |
| 8 | `df.std()` | Pandas | har feature ka standard deviation | 1 |
| 9 | `df.duplicated()` | Pandas | duplicates ginna (1 mila) | 1 |
| 10 | `df.drop_duplicates()` | Pandas | 150 → 149 rows | 1 |
| 11 | `df.isnull()` | Pandas | har column me kitne missing | 1 |
| 12 | `df.fillna()` | Pandas | numeric → mean se, species → mode se | 2 |
| 13 | `.mode()[0]` | Pandas | categorical column (species) ka missing fill | 1 |
| 14 | `StandardScaler()` | scikit-learn | standardization demo | 6 |
| 15 | `.fit_transform(X)` | scikit-learn | StandardScaler & MinMaxScaler | 7 |
| 16 | `MinMaxScaler()` | scikit-learn | normalization demo | 1 |
| 17 | `value_counts()` | Pandas | class balance: 50 / 50 / 49 + proportions | 1 |
| 18 | `train_test_split()` | scikit-learn | 80:20, `random_state=42`, `stratify=Y` | 8 |
| 19 | `df.drop(columns=)` | Pandas | 'class' hata ke sirf features ka variance | 1 |
| 20 | `df.var()` | Pandas | kam variance wala feature (f2) hatao | 1 |
| 21 | `df.corr()` | Pandas | aapas me highly correlated features (f3–f4) pakadna | 1 |
| 22 | `sort_values()` | Pandas | variance / correlation bade se chhote (`ascending=False`) | 1 |
| 23 | `.abs() / .unstack()` | Pandas | corr matrix → (feature1, feature2) pairs, phir 0.9 se upar filter | 1 |

**Optional / skip kar sakte ho:**
- `pd.DataFrame(X_scaled, columns=...)` — scaled array ko sirf table jaisa print karne ke liye

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Pandas | `import pandas as pd` | load, explore, clean, var, corr — sab kuch |
| NumPy | `import numpy as np` | sirf `np.number` (numeric columns chunne ke liye) |
| scikit-learn | `from sklearn.preprocessing import StandardScaler, MinMaxScaler`<br>`from sklearn.model_selection import train_test_split` | scaling + split |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> A1
    subgraph PA["PART A - Exploration + Preprocessing (iris.csv)"]
        A1["Load<br/>df = pd.read_csv('iris.csv')"]:::load --> A2["Explore<br/>head(), shape = (150, 5), columns,<br/>df['sepallengthcm'].head(), describe()"]:::load
        A2 --> A3["Numeric columns<br/>select_dtypes(include=np.number).columns<br/>phir mean() aur std()"]:::prep
        A3 --> A4["Duplicates<br/>duplicated().sum() = 1<br/>drop_duplicates() : 150 se 149 rows"]:::prep
        A4 --> A5["Missing values<br/>isnull().sum()<br/>numeric: fillna(mean)<br/>species: fillna(mode()[0])"]:::prep
        A5 --> A6["Standardization<br/>StandardScaler().fit_transform(X)<br/>mean 0, std 1"]:::prep
        A6 --> A7["Normalization<br/>MinMaxScaler().fit_transform(X)<br/>range 0 se 1"]:::prep
        A7 --> A8["Class balance<br/>value_counts() : 50, 50, 49<br/>normalize=True : proportions"]:::eval
        A8 --> A9["Split<br/>train_test_split(test_size=0.20,<br/>random_state=42, stratify=Y)<br/>119 train, 30 test"]:::prep
    end
    A9 --> B1
    subgraph PB["PART B - Feature Selection (IRIS.csv)"]
        B1["Load + describe()"]:::load --> B2["Variance<br/>drop(columns='class').var()<br/>.sort_values(ascending=False)"]:::eval
        B2 --> B3{"Sabse kam variance?<br/>f2 = 0.19"}
        B3 -->|"f2 hatao"| B4["Correlation<br/>df.corr()<br/>corr.abs().unstack() = pairs<br/>0.9 se upar wale pairs sort"]:::eval
        B4 --> B5{"f3 aur f4 corr = 0.963<br/>dono same info"}
        B5 -->|"class se corr: f4 0.957, f3 0.949<br/>to f3 hatao"| B6["Final features<br/>f1 aur f4"]:::model
    end
    B6 --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Preprocessing ka order (DMSNBS):** **D**uplicates → **M**issing → **S**tandardize → **N**ormalize → **B**alance → **S**plit.
- **Feature selection ke 2 rule:** (1) kam variance = kam info → hatao. (2) do features aapas me highly correlated = ek hatao (jiska class se correlation kam ho).
- Standardization vs Normalization: **Standard = mean 0, std 1** (z-score); **MinMax = 0 se 1**.
- `stratify=Y` → train aur test dono me classes ka ratio same rehta hai.
- ⚠️ **Record ki chhoti galti:** `numeric_columns` me `species` bhi aa jata hai (kyunki 1/2/3 number hain) — isliye `X_train.shape = (119, 5)` aaya (label X me ghus gaya). Sahi tareeka: `X = df.drop(columns="species")`.
- Scaler pattern `obj = Scaler()` → `obj.fit_transform(X)` — Lab 11, 13, 14, 18, 19 me bhi yahi.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
# ================= PART A : Exploration + Preprocessing =================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("iris.csv")
print("First 5 observations:")
print(df.head())
print("Shape:", df.shape)
print("Columns:", list(df.columns))

print("--- Particular column ---")
print(df["sepallengthcm"].head())

print("--- Summary statistics ---")
print(df.describe())

numeric_columns = df.select_dtypes(include=np.number).columns
print("--- Mean ---")
print(df[numeric_columns].mean())
print("--- Standard deviation ---")
std_values = df[numeric_columns].std()
print(std_values)

print("--- Duplicate values ---")
print("Duplicates before removal:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates after removal:", df.duplicated().sum())

print("--- Missing values ---")
print(df.isnull().sum())
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())
if "species" in df.columns:
    df["species"] = df["species"].fillna(df["species"].mode()[0])
print("Missing values after processing:", df.isnull().sum().sum())

print("--- Standardization ---")
X = df[numeric_columns]
standard_scaler = StandardScaler()
X_standardized = standard_scaler.fit_transform(X)
X_standardized = pd.DataFrame(X_standardized, columns=numeric_columns)
print(X_standardized.head())

print("--- Normalization ---")
min_max_scaler = MinMaxScaler()
X_normalized = min_max_scaler.fit_transform(X)
X_normalized = pd.DataFrame(X_normalized, columns=numeric_columns)
print(X_normalized.head())

print("--- Data Balancing ---")
print(df["species"].value_counts())
print("--- Class proportions ---")
print(df["species"].value_counts(normalize=True))

print("--- Train-Test Split ---")
X = df[numeric_columns]
Y = df["species"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20,
                                                    random_state=42, stratify=Y)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("Y_train:", Y_train.shape)
print("Y_test:", Y_test.shape)

# ================= PART B : Statistics + Feature Selection =================
import pandas as pd

df = pd.read_csv("IRIS.csv")
# 1. Descriptive statistics
print(df.describe())
# 2. Variance
print(f"Variance:\n{df.drop(columns='class').var()}")
# 3. Correlation matrix
print(f"Correlation matrix:\n{df.corr()}")
# 4. Variance in order
print(df.drop(columns='class').var().sort_values(ascending=False))
# 5. Find highly correlated pairs
corr_matrix = df.corr(numeric_only=True)
corr_pairs = corr_matrix.abs().unstack()
strong_pairs = corr_pairs[corr_pairs > 0.9].sort_values(ascending=False)
print(strong_pairs)
```
</details>

---
⬅️ [Lab 2](Lab-02_Basic-Statistics.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 5](Lab-05_ANN-Backpropagation.md) ➡️
