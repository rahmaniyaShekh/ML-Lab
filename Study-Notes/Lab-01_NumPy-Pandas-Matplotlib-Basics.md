# Lab 01 — Basic Exercises: NumPy, Pandas, Matplotlib

[🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 2](Lab-02_Basic-Statistics.md) ➡️

> **Ek line me:** Teeno basic libraries ka "hello world" — NumPy se arrays & maths, Pandas se tables, Matplotlib se graphs. Last me IRIS dataset pe chhota mini-project.

| Dataset | Kya hai |
|---|---|
| Artificial (khud banaye) arrays / lists | NumPy, Pandas, Matplotlib ke methods test karne ke liye |
| `IRIS.csv` (150 rows) | columns `f1, f2, f3, f4, class` — mini project ke liye |

## 1. Program kya karta hai aur kaise

16 chhote exercises, **3 hisse + 1 mini project**:

| Part | Exercises | Kya seekhte hain |
|---|---|---|
| **NumPy** (1–5) | array banana, indexing/slicing, `+ − × ÷`, mean/std/median/min/max, `dot` & transpose | numbers ka fast kaam |
| **Pandas** (6–10) | Series/DataFrame, `read_csv`, filter, missing value fill, `describe` | table (rows/columns) ka kaam |
| **Matplotlib** (11–15) | line, bar, histogram, pie, scatter | data ko graph me dikhana |
| **Mini project** (16) | IRIS: `describe()` + class-wise coloured scatter | teeno ek saath |

**Kaise (step by step):**
1. **Import:** `np`, `pd`, `plt` — teen short naam.
2. **NumPy:** `np.array([...])` se array. List me list = 2D, list me list me list = 3D.
   - Indexing `arr[0]` (pehla), `arr[-1]` (aakhri), `arr[1:4]` (index 1, 2, 3 — **4 shamil nahi**).
   - `A + B`, `A * B` → **element-wise** (loop ki zaroorat nahi). Matrix multiply ke liye `np.dot(A, B)`.
   - Stats: `data.mean()`, `data.std()` (method form) aur `np.median(data)`, `np.min()`, `np.max()` (function form) — dono chalte hain.
3. **Pandas:** dict `{"col": [values]}` → `pd.DataFrame(...)` = table.
   - `pd.read_csv("IRIS.csv")` → `df.head()` se pehli 5 rows.
   - Filter: `df[df["Marks"] > 80]` → condition ko hi `df[ ]` ke andar daal do.
   - Missing: `np.nan` = khaali value → `fillna(df["Marks"].mean())` se average bhar do.
   - `df.describe()` → count, mean, std, min, 25 %, 50 %, 75 %, max ek saath.
4. **Matplotlib:** har graph = `plt.<type>(data)` → `plt.show()`.
5. **Mini project:** IRIS read → `describe()` → `plt.scatter(df["f1"], df["f4"], c=df["class"], cmap="rainbow")` → teeno flower classes alag colour me.

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `np.array()` | NumPy | 1D / 2D / 3D arrays banana, maths-stats-matrix exercises | 4 |
| 2 | `np.mean()` | NumPy | `data.mean()` — array ka average | 4 |
| 3 | `np.std()` | NumPy | `data.std()` — array ka std | 2 |
| 4 | `np.median()` | NumPy | data ka median | 2 |
| 5 | `np.min() / np.max()` | NumPy | data ka min aur max | 5 |
| 6 | `np.dot()` | NumPy | matrix multiply A·B | 2 |
| 7 | `.T` | NumPy | `A.T` matrix ka transpose | 3 |
| 8 | `pd.Series()` | Pandas | Series banana ka demo | 1 |
| 9 | `pd.DataFrame()` | Pandas | dict `{"Name": [...], "Marks": [...]}` se table | 3 |
| 10 | `pd.read_csv()` | Pandas | IRIS.csv (read CSV + mini project) | 7 |
| 11 | `df.head()` | Pandas | CSV sahi load hua? check | 2 |
| 12 | `np.nan` | NumPy | jaan-bujh kar missing value daalna → `fillna` practice | 1 |
| 13 | `df.fillna()` | Pandas | NaN ko mean se bharna | 2 |
| 14 | `df.mean()` | Pandas | `df["Marks"].mean()` → missing value bharne ke liye | 2 |
| 15 | `df.describe()` | Pandas | marks + IRIS ki summary | 3 |
| 16 | `plt.plot()` | Matplotlib | line plot | 6 |
| 17 | `plt.show()` | Matplotlib | har plot ke end me | 12 |
| 18 | `plt.bar()` | Matplotlib | bar chart | 4 |
| 19 | `plt.hist()` | Matplotlib | marks distribution, `bins=5` | 2 |
| 20 | `plt.pie()` | Matplotlib | subjects ka share | 2 |
| 21 | `plt.scatter()` | Matplotlib | scatter + IRIS mini project (`c=class, cmap='rainbow'`) | 7 |

**Optional / skip kar sakte ho:**
- `plt.title()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| NumPy | `import numpy as np` | arrays, maths, stats, matrix, `np.nan` |
| Pandas | `import pandas as pd` | Series, DataFrame, CSV, filter, fillna, describe |
| Matplotlib | `import matplotlib.pyplot as plt` | line, bar, hist, pie, scatter |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> I["Import<br/>numpy as np, pandas as pd,<br/>matplotlib.pyplot as plt"]:::load
    I --> N1
    subgraph NP["PART 1 - NumPy (Ex 1-5)"]
        N1["Ex1 - Array banao<br/>np.array: 1D, 2D, 3D"]:::prep --> N2["Ex2 - Indexing / Slicing<br/>arr[0], arr[-1], arr[1:4]"]:::prep
        N2 --> N3["Ex3 - Element-wise maths<br/>A+B, A-B, A*B, A/B"]:::prep
        N3 --> N4["Ex4 - Stats<br/>data.mean(), data.std(),<br/>np.median, np.min, np.max"]:::prep
        N4 --> N5["Ex5 - Matrix<br/>np.dot(A, B) aur A.T"]:::prep
    end
    N5 --> P1
    subgraph PD["PART 2 - Pandas (Ex 6-10)"]
        P1["Ex6 - pd.Series + pd.DataFrame<br/>dict se table"]:::load --> P2["Ex7 - pd.read_csv('IRIS.csv')<br/>df.head()"]:::load
        P2 --> P3["Ex8 - Filter<br/>df[df['Marks'] > 80]"]:::load
        P3 --> P4["Ex9 - Missing value<br/>np.nan ko fillna(mean) se bharo"]:::load
        P4 --> P5["Ex10 - df.describe()<br/>count, mean, std, min, quartiles, max"]:::eval
    end
    P5 --> M1
    subgraph MP["PART 3 - Matplotlib (Ex 11-15), har graph ke baad plt.show()"]
        M1["Ex11 - plt.plot (line)"]:::plot --> M2["Ex12 - plt.bar"]:::plot
        M2 --> M3["Ex13 - plt.hist, bins=5"]:::plot
        M3 --> M4["Ex14 - plt.pie, labels + autopct"]:::plot
        M4 --> M5["Ex15 - plt.scatter"]:::plot
    end
    M5 --> MINI["Ex16 - Mini Project (IRIS)<br/>read_csv, describe(),<br/>scatter f1 vs f4, c=class, cmap=rainbow"]:::plot
    MINI --> E(["END"]):::io
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **NumPy = maths, Pandas = table, Matplotlib = graph.** Jo kaam karna hai uski library pehchano.
- `data.mean()` (method) aur `np.mean(data)` (function) — **dono same** answer. NumPy me dono form chalte hain.
- `A * B` = element-wise ✖️; asli matrix multiplication = `np.dot(A, B)`.
- Slicing `[1:4]` me **end shamil nahi** hota (1, 2, 3).
- Filter pattern: `df[ condition ]` — condition = `df["col"] > value`.
- Class-wise colour ki one-line trick: `c=labels, cmap="rainbow"` (Lab 15, 19 me bhi).
- Record me path `../Data/IRIS.csv` hai; yahan simple `IRIS.csv` likha — file jahan rakhi ho wahi path do.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Creating Arrays (1D, 2D, 3D)
a = np.array([10, 20, 30, 40])
print(a)
b = np.array([[1, 2, 3], [4, 5, 6]])
print(b)
c = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print(c)

# 2. Indexing and Slicing
arr = np.array([10, 20, 30, 40, 50])
print(arr[0])
print(arr[-1])
print(arr[1:4])

# 3. Mathematical Operations (element-wise)
A = np.array([1, 2, 3])
B = np.array([4, 5, 6])
print(A + B)
print(A - B)
print(A * B)
print(A / B)

# 4. Statistical Functions
data = np.array([12, 15, 18, 20, 25])
print(data.mean())
print(data.std())
print(np.median(data))
print(np.min(data))
print(np.max(data))

# 5. Matrix Operations
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(np.dot(A, B))
print(A.T)  # Transpose of A

# 6. Series and DataFrame (Pandas)
s = pd.Series([10, 20, 30, 40])
print(s)
df = pd.DataFrame({"Name": ["Arun", "Ravi", "Priya"],
                   "Age": [20, 28, 25],
                   "Marks": [90, 85, 95]})
print(df)

# 7. Read CSV
df = pd.read_csv("IRIS.csv")
print(df.head())

# 8. Filter Data
df = pd.DataFrame({"Name": ["Arun", "Ravi", "Priya", "Sita"],
                   "Marks": [90, 75, 95, 60]})
print(df[df["Marks"] > 80])

# 9. Missing Values
df = pd.DataFrame({"Name": ["Arun", "Ravi", "Priya"],
                   "Marks": [90, np.nan, 95]})
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())
print(df)

# 10. Statistics
df = pd.DataFrame({"Marks": [90, 80, 85, 95, 88]})
print(df.describe())

# 11. Line Plot
plt.plot([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
plt.title("Line Plot")
plt.show()

# 12. Bar Chart
plt.bar(["Python", "C", "Java", "AI"], [85, 70, 90, 95])
plt.show()

# 13. Histogram
plt.hist([60, 70, 75, 80, 85, 90, 95, 75, 80], bins=5)
plt.show()

# 14. Pie Chart
plt.pie([30, 20, 15, 35], labels=["Python", "Java", "C++", "AI"], autopct="%1.1f%%")
plt.show()

# 15. Scatter Plot
plt.scatter([150, 155, 160, 165, 170], [45, 50, 55, 60, 68])
plt.show()

# 16. Mini Project (IRIS Dataset)
df = pd.read_csv("IRIS.csv")
print(df.describe())
plt.scatter(df["f1"], df["f4"], c=df["class"], cmap="rainbow", marker="o")
plt.show()
```
</details>

---
[🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 2](Lab-02_Basic-Statistics.md) ➡️
