from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
ALPHA = 0.05

# 7.2. Оценивание модели методом наименьших квадратов.
data = pd.read_excel(BASE_DIR / "hetero_data.xlsx")
x = data["X"].to_numpy(dtype=float)
y = data["Y"].to_numpy(dtype=float)

# Первый столбец единиц соответствует свободному члену.
X = np.column_stack([np.ones(len(x)), x])
n, k = X.shape
xtx_inv = np.linalg.inv(X.T @ X)
b = xtx_inv @ X.T @ y
e = y - X @ b  # Остатки равны фактическим значениям минус прогноз.

# Тест Бреуша — Пагана в варианте Кёнкера.
# H0 предполагает постоянную дисперсию ошибок.
e2 = e ** 2
aux_b = np.linalg.lstsq(X, e2, rcond=None)[0]
aux_resid = e2 - X @ aux_b
tss = np.sum((e2 - e2.mean()) ** 2)
r2_aux = 1 - np.sum(aux_resid ** 2) / tss
lm = n * r2_aux
p_bp = stats.chi2.sf(lm, k - 1)

# Обычные стандартные ошибки при постоянной дисперсии.
cov_ols = (e @ e) / (n - k) * xtx_inv
se_ols = np.sqrt(np.diag(cov_ols))

# 7.3. Робастная поправка HC1 к ковариационной матрице.
# Коэффициенты остаются прежними, стандартные ошибки пересчитываются.
xe = X * e[:, None]
cov_hc1 = n / (n - k) * xtx_inv @ (xe.T @ xe) @ xtx_inv
se_hc1 = np.sqrt(np.diag(cov_hc1))

# Для каждого коэффициента выводим оценку, ошибку и 95%-й интервал.
t_crit = stats.t.ppf(1 - ALPHA / 2, n - k)
for label, se in [("Обычный МНК", se_ols), ("МНК с HC1", se_hc1)]:
    print(f"\n{label}")
    for i, name in enumerate(["const", "X"]):
        t = b[i] / se[i]
        p = 2 * stats.t.sf(abs(t), n - k)
        lo, hi = b[i] - t_crit * se[i], b[i] + t_crit * se[i]
        print(f"{name}: b = {b[i]:.4f}, se = {se[i]:.4f}, "
              f"t = {t:.3f}, p = {p:.4g}, 95% ДИ [{lo:.4f}; {hi:.4f}]")

print(f"\nБреуш — Паган: LM = {lm:.4f}, p = {p_bp:.4f}")
print("Отвергаем H0 о постоянной дисперсии." if p_bp < ALPHA
      else "Нет оснований отвергнуть H0 о постоянной дисперсии.")
