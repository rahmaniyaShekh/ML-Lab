# Lab 02 — Basic Statistics using Python

⬅️ [Lab 1](Lab-01_NumPy-Pandas-Matplotlib-Basics.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 3](Lab-03_Data-Preprocessing-Feature-Selection.md) ➡️

> **Ek line me:** 10 students ke marks pe saare basic statistics (mean, median, mode, range, quartiles, IQR, variance, std, z-score) nikalo aur 5 tarah ke graph banao.

| Dataset | Value |
|---|---|
| `marks` | `[45, 67, 89, 56, 78, 91, 62, 74, 85, 69]` |
| Mode ke liye alag data | `[2, 4, 5, 5, 6, 7, 8, 8, 9]` |

## 1. Program kya karta hai aur kaise

| # | Measure | Formula (yaad rakho) | Code | Record answer |
|---:|---|---|---|---|
| 1 | Mean | Σx / n | `np.mean(marks)` | 71.6 |
| 2 | Median | beech wali value | `np.median(marks)` | 71.5 |
| 3 | Mode | sabse zyada baar | `mode(data)` (statistics module) | 5 |
| 4 | Range | max − min | `max(marks) - min(marks)` (core Python) | 46 |
| 5 | Quartiles | 25 / 50 / 75 percentile | `np.percentile(marks, 25)` … | Q1 63.25, Q2 71.5, Q3 83.25 |
| 6 | IQR | Q3 − Q1 | percentile(75) − percentile(25) | 20.0 |
| 7 | Variance | Σ(x − μ)² / N | `np.var(marks)`; sample → `ddof=1` | 197.64 / 219.6 |
| 8 | Std dev | √variance | `np.std(marks)`; sample → `ddof=1` | 14.06 / 14.82 |
| 9 | Z-score | (x − μ) / σ | `(np.array(marks) - mean) / std` | −1.89 … 1.38 |
| 10 | Summary | sab ek saath | `pd.DataFrame({"Marks": marks}).describe()` | — |

**Phir 5 graphs:** histogram (`plt.hist`), box plot (`plt.boxplot`), bar (`plt.bar`), pie (`plt.pie`), line (`plt.plot`) — har ek ke baad `plt.show()`.

**Kaise:** marks ek simple Python list hai. NumPy ke stats functions list ko seedha le lete hain. Sirf z-score me `np.array(marks)` banana padta hai, kyunki **list − number** Python me error deta hai, par **array − number** har element se minus kar deta hai.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `np.mean()` | NumPy | marks ka mean (71.6) + z-score formula me | 4 |
| 2 | `np.median()` | NumPy | marks ka median (71.5) | 2 |
| 3 | `statistics.mode()` | Python std-lib | mode (NumPy me mode nahi hota) | 1 |
| 4 | `np.percentile()` | NumPy | Q1 (25), Q2 (50), Q3 (75) → IQR = Q3 − Q1 | 1 |
| 5 | `np.var()` | NumPy | population variance (197.64) aur sample variance (219.6) | 1 |
| 6 | `np.std()` | NumPy | population std; `ddof=1` → sample std; z-score me σ | 2 |
| 7 | `np.array()` | NumPy | marks list → array, taaki `(arr - mean) / std` se z-score nikle | 4 |
| 8 | `pd.DataFrame()` | Pandas | marks list → table, taaki `describe()` chale | 3 |
| 9 | `df.describe()` | Pandas | marks summary (saare stats cross-check) | 3 |
| 10 | `plt.hist()` | Matplotlib | marks distribution, `bins=5` | 2 |
| 11 | `plt.show()` | Matplotlib | har plot ke end me | 12 |
| 12 | `plt.boxplot()` | Matplotlib | marks ka spread ek nazar me | 1 |
| 13 | `plt.bar()` | Matplotlib | subjects ke marks | 4 |
| 14 | `plt.pie()` | Matplotlib | subjects ka share | 2 |
| 15 | `plt.plot()` | Matplotlib | line graph (temperature) | 6 |

**Optional / skip kar sakte ho:**
- `np.round()` — z-score ko sirf 2 decimal me dikhane ke liye
- `plt.figure(figsize=), plt.title(), plt.xlabel(), plt.ylabel(), plt.grid()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | mean, median, percentile, var, std, array |
| Pandas | `import pandas as pd` | DataFrame + `describe()` summary |
| Matplotlib | `import matplotlib.pyplot as plt` | hist, boxplot, bar, pie, line |
| statistics (std-lib) | `from statistics import mode` | mode (NumPy me mode function nahi hai) |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> I["Import<br/>numpy, pandas, matplotlib.pyplot,<br/>from statistics import mode"]:::load
    I --> D["Data<br/>marks = list of 10 values"]:::load
    D --> C1["Central tendency<br/>np.mean = 71.6<br/>np.median = 71.5<br/>mode(data) = 5"]:::eval
    C1 --> C2["Spread<br/>Range = max - min = 46<br/>np.percentile 25, 50, 75 = Q1, Q2, Q3<br/>IQR = Q3 - Q1 = 20"]:::eval
    C2 --> C3["Variance and Std<br/>np.var, np.std = population (divide by N)<br/>ddof=1 = sample (divide by n-1)"]:::eval
    C3 --> C4["Z-score<br/>z = (np.array(marks) - mean) / std<br/>har mark mean se kitne std door"]:::eval
    C4 --> C5["Summary table<br/>pd.DataFrame with column Marks<br/>.describe()"]:::eval
    C5 --> G1["plt.hist(marks, bins=5)"]:::plot
    G1 --> G2["plt.boxplot(marks)"]:::plot
    G2 --> G3["plt.bar(subjects, values)"]:::plot
    G3 --> G4["plt.pie(values, labels=subjects, autopct)"]:::plot
    G4 --> G5["plt.plot(days, temperature, marker='o')<br/>har graph ke baad plt.show()"]:::plot
    G5 --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **Order yaad:** centre (mean, median, mode) → spread (range, quartiles, IQR, var, std) → z-score → describe → graphs.
- **Viva favourite:** `describe()` ka std = **14.82** (sample, n−1) jabki `np.std()` = **14.06** (population, N). Same banana ho toh `np.std(marks, ddof=1)`.
- `np.percentile(marks, 50)` = median (Q2) — dono 71.5.
- Mode NumPy me nahi → `from statistics import mode`.
- Box plot me dabba = Q1 se Q3 (IQR), beech ki line = median.
- `max()`, `min()` yahan core Python ke hain (list pe) — isliye master table me nahi.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statistics import mode

marks = [45, 67, 89, 56, 78, 91, 62, 74, 85, 69]

# 1. Mean
mean = np.mean(marks)
print(f"Mean: {mean}")

# 2. Median
median = np.median(marks)
print(f"Median: {median}")

# 3. Mode
data = [2, 4, 5, 5, 6, 7, 8, 8, 9]
print(f"Mode = {mode(data)}")

# 4. Maximum, Minimum and Range
print(f"Maximum: {max(marks)}")
print(f"Minimum: {min(marks)}")
print(f"Range: {max(marks) - min(marks)}")

# 5. Quartiles
print(f"Q1 = {np.percentile(marks, 25)}")
print(f"Q2 = {np.percentile(marks, 50)}")
print(f"Q3 = {np.percentile(marks, 75)}")

# 6. Inter-Quartile Range
print(f"IQR = {np.percentile(marks, 75) - np.percentile(marks, 25)}")

# 7. Variance and Standard Deviation
print(f"Population variance = {np.var(marks)}")
print(f"Sample Variance = {np.var(marks, ddof=1)}")
print(f"Population Standard deviation = {np.std(marks)}")
print(f"Sample Standard deviation = {np.std(marks, ddof=1)}")

# 8. Z-scores
mean = np.mean(marks)
std = np.std(marks)
z = (np.array(marks) - mean) / std
print("Z-scores:")
print(np.round(z, 2))

# 9. DataFrame and Summary Statistics
df = pd.DataFrame({"Marks": marks})
print("Summary statistics:")
print(df.describe())

# 10. Histogram
plt.figure(figsize=(6, 4))
plt.hist(marks, bins=5)
plt.title("Histogram")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.show()

# 11. Box Plot
plt.figure(figsize=(6, 4))
plt.boxplot(marks)
plt.title("Box Plot")
plt.show()

# 12. Bar Chart
subjects = ["Math", "Physics", "Chemistry", "English", "Biology"]
values = [80, 75, 90, 85, 78]
plt.figure(figsize=(6, 4))
plt.bar(subjects, values)
plt.title("Bar Chart")
plt.ylabel("Marks")
plt.show()

# 13. Pie Chart
plt.figure(figsize=(6, 6))
plt.pie(values, labels=subjects, autopct="%1.1f%%", startangle=90)
plt.title("Pie Chart")
plt.show()

# 14. Line Graph
days = [1, 2, 3, 4, 5, 6, 7]
temperature = [30, 31, 29, 33, 35, 34, 32]
plt.figure(figsize=(6, 4))
plt.plot(days, temperature, marker='o')
plt.title("Line Graph")
plt.xlabel("Day")
plt.ylabel("Temperature")
plt.grid(True)
plt.show()
```
</details>

---
⬅️ [Lab 1](Lab-01_NumPy-Pandas-Matplotlib-Basics.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 3](Lab-03_Data-Preprocessing-Feature-Selection.md) ➡️
