# Lab 06 — Simple Linear Regression (Salary vs Experience)

⬅️ [Lab 5](Lab-05_ANN-Backpropagation.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 7](Lab-07_Distance-Measures.md) ➡️

> **Ek line me:** Years of Experience (X) se Salary (Y) predict karne ke liye ek **seedhi line** `Y = b0 + b1·X` fit karo, 5 metrics se check karo, aur train/test dono pe line plot karo.

| Dataset | X | Y | Split | Record result |
|---|---|---|---|---|
| `salary_data.csv` (30 rows) | `YearsExperience` → `iloc[:, :-1]` | `Salary` → `iloc[:, 1]` | 20 train / 10 test | R² = 0.975 |

## 1. Program kya karta hai aur kaise

1. **Load:** `pd.read_csv("salary_data.csv")`.
2. **X, Y:** `X = iloc[:, :-1].values` → **2D** (30, 1) · `Y = iloc[:, 1].values` → **1D** (30,).
3. **Split:** `train_test_split(X, Y, test_size=1/3, random_state=0)` → 20 / 10.
4. **Model:** `regressor = LinearRegression()` → `fit(X_train, Y_train)` → best line (b0 = intercept, b1 = slope) seekhta hai — wahi line jiska squared error sabse kam ho.
5. **Predict:** `Y_pred = regressor.predict(X_test)`.
6. **Evaluate:**

| Metric | Formula | Code | Record |
|---|---|---|---|
| MSE | mean((y − ŷ)²) | `mean_squared_error(Y_test, Y_pred)` | 21026037.33 |
| RMSE | √MSE | `pow(MSE, 0.5)` | 4585.42 |
| MAE | mean(\|y − ŷ\|) | `mean_absolute_error(Y_test, Y_pred)` | 3426.43 |
| MAPE | mean(\|(ŷ − y)/y\|) × 100 | `np.mean(np.abs((Y_pred - Y_test) / Y_test) * 100)` | 5.26 % |
| R² | 1 − SS_res / SS_tot | `r2_score(Y_test, Y_pred)` | 0.975 |

7. **Plot:** red points = actual (`plt.scatter`), blue line = model (`plt.plot(X_train, regressor.predict(X_train))`) — pehle training set, phir test set (line same rehti hai).

## 2. Functions used (master list se) — aur kyun

| # | Function | Library | Is lab me kyun use hua | Freq (17 labs me) |
|---:|---|---|---|:---:|
| 1 | `pd.read_csv()` | Pandas | salary_data.csv | 7 |
| 2 | `df.iloc[ ]` | Pandas | `[:, :-1]` = X (last chhod ke), `[:, 1]` = Y | 5 |
| 3 | `.values` | Pandas | iloc ka result → array (sklearn ke liye) | 5 |
| 4 | `train_test_split()` | scikit-learn | `test_size=1/3`, `random_state=0` → 20 / 10 | 8 |
| 5 | `LinearRegression()` | scikit-learn | experience → salary | 1 |
| 6 | `.fit(X, y)` | scikit-learn | best-fit line seekhna | 9 |
| 7 | `.predict(X)` | scikit-learn | test salary + line ke liye train pe bhi | 8 |
| 8 | `mean_squared_error() / mean_absolute_error()` | scikit-learn | MSE (→ RMSE = MSE ** 0.5) aur MAE | 1 |
| 9 | `np.abs()` | NumPy | MAPE me \|(pred − actual) / actual\| | 2 |
| 10 | `np.mean()` | NumPy | MAPE = APE (percentage errors) ka mean | 4 |
| 11 | `r2_score()` | scikit-learn | R² = 0.975 | 1 |
| 12 | `plt.scatter()` | Matplotlib | actual data points (red) | 7 |
| 13 | `plt.plot()` | Matplotlib | regression line (blue) | 6 |
| 14 | `plt.show()` | Matplotlib | har plot ke end me | 12 |

**Optional / skip kar sakte ho:**
- `plt.title(), plt.xlabel(), plt.ylabel()` — sirf sajawat (cosmetic)

## 3. Libraries

| Library | Import | Is lab me kaam |
|---|---|---|
| Pandas | `import pandas as pd` | CSV load + `iloc` |
| NumPy | `import numpy as np` | MAPE (`np.abs`, `np.mean`) |
| Matplotlib | `import matplotlib.pyplot as plt` | scatter + regression line |
| scikit-learn | `from sklearn.model_selection import train_test_split`<br>`from sklearn.linear_model import LinearRegression`<br>`from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score` | split, model, metrics |

## 4. Flow Diagram

> Colour: 🟦 Load/Data · 🟨 Prepare · 🟩 Model/Core · 🟥 Evaluate/Result · 🟪 Plot · ⬜ Start/End

```mermaid
flowchart TD
    S(["START"]):::io --> L["Load<br/>dataset = pd.read_csv('salary_data.csv')<br/>30 rows: YearsExperience, Salary"]:::load
    L --> XY["X, Y alag karo<br/>X = iloc[:, :-1].values : 2D (30, 1)<br/>Y = iloc[:, 1].values : 1D"]:::load
    XY --> SP["Split<br/>train_test_split(test_size=1/3, random_state=0)<br/>20 train, 10 test"]:::prep
    SP --> M["regressor = LinearRegression()"]:::model
    M --> F["regressor.fit(X_train, Y_train)<br/>best line Y = b0 + b1 * X seekho"]:::model
    F --> P["Y_pred = regressor.predict(X_test)"]:::model
    P --> EV["Evaluate<br/>MSE = mean_squared_error, RMSE = sqrt(MSE)<br/>MAE = mean_absolute_error<br/>MAPE = np.mean(np.abs((Y_pred - Y_test) / Y_test)) * 100<br/>R2 = r2_score = 0.975"]:::eval
    F --> G1["Training plot<br/>plt.scatter(X_train, Y_train) red points<br/>plt.plot(X_train, regressor.predict(X_train)) blue line<br/>plt.show()"]:::plot
    G1 --> G2["Test plot<br/>plt.scatter(X_test, Y_test) + same line<br/>plt.show()"]:::plot
    EV --> E(["END"]):::io
    G2 --> E
    classDef io fill:#e5e7eb,stroke:#374151,color:#111111
    classDef load fill:#dbeafe,stroke:#1d4ed8,color:#111111
    classDef prep fill:#fef3c7,stroke:#b45309,color:#111111
    classDef model fill:#dcfce7,stroke:#15803d,color:#111111
    classDef eval fill:#fce7f3,stroke:#be185d,color:#111111
    classDef plot fill:#ede9fe,stroke:#6d28d9,color:#111111
```

## 5. Yaad rakhne ki tricks + exam tips

- **X hamesha 2D, y 1D:** `iloc[:, :-1]` (slice → 2D) vs `iloc[:, 1]` (single number → 1D). sklearn ko X 2D chahiye.
- `:-1` = "last column chhod ke sab".
- **Metric order `(y_true, y_pred)`** — record me MSE/MAE me `(Y_pred, Y_test)` ulta likha hai; MSE/MAE symmetric hain toh answer same, par `r2_score` me order se answer badal jata hai. Isliye habit: pehle actual, phir predicted.
- RMSE = `pow(MSE, 0.5)` (core Python) ya `np.sqrt(MSE)` — dono same.
- Syllabus me "sum of residual error" bhi likha hai: chahiye toh `np.sum(Y_test - Y_pred)` ek line add kar do.
- Plot me line ke liye **model ka predict** use hota hai, actual Y nahi.

## 6. Self-check code

> Pehle upar ka flow diagram dekh ke **khud likho**, phir yahan se match karo.

<details>
<summary>👉 Code dekhne ke liye click karo</summary>

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

dataset = pd.read_csv("salary_data.csv")
X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, 1].values
print(X)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=1/3, random_state=0)
print("Length of X_train:", len(X_train))
print("Length of X_test:", len(X_test))

regressor = LinearRegression()
regressor.fit(X_train, Y_train)
Y_pred = regressor.predict(X_test)

MSE = mean_squared_error(Y_test, Y_pred)
RMSE = pow(MSE, 0.5)
print(f'MSE: {MSE}', f'RMSE: {RMSE}')
mae = mean_absolute_error(Y_test, Y_pred)
print(f'MAE: {mae}')
APE = np.abs((Y_pred - Y_test) / Y_test) * 100
MAPE = np.mean(APE)
print(f'MAPE: {MAPE}')
r2 = r2_score(Y_test, Y_pred)
print("R-squared:", r2)

plt.scatter(X_train, Y_train, color="red")
plt.plot(X_train, regressor.predict(X_train), color='blue')
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

plt.scatter(X_test, Y_test, color='red')
plt.plot(X_test, regressor.predict(X_test), color='blue')
plt.title('Salary vs Experience (Testing set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()
```
</details>

---
⬅️ [Lab 5](Lab-05_ANN-Backpropagation.md) · [🏠 Index](README.md) · [📋 Functions Master](00_Functions_Master.md) · [Lab 7](Lab-07_Distance-Measures.md) ➡️
