import numpy as np
import pandas as pd

rng = np.random.RandomState(42)  # фиксируем seed, чтобы данные воспроизводились
n = 50
x = np.arange(1, n + 1)          # X_i = i, i = 1..50

# ---------------------------------------------------------------
# 7.1. Гетероскедастичность: Y_i = 10 + 2*X_i + eps_i,
#      eps_i ~ N(0, sigma_i^2), sigma_i = k * X_i
# ---------------------------------------------------------------
k = 0.5
sigma = k * x
eps = rng.normal(loc=0, scale=sigma)
y = 10 + 2 * x + eps

pd.DataFrame({"X": x, "Y": y}).to_excel("hetero_data.xlsx", index=False)

# ---------------------------------------------------------------
# 7.5. Автокорреляция: Y_t = 10 + 2*X_t + eps_t,
#      eps_t = rho * eps_{t-1} + u_t, u_t ~ N(0, 1), rho = 0.7
# ---------------------------------------------------------------
rho = 0.7
u = rng.normal(loc=0, scale=1, size=n)
eps_ar = np.zeros(n)
eps_ar[0] = u[0]
for t in range(1, n):
    eps_ar[t] = rho * eps_ar[t - 1] + u[t]
y_ar = 10 + 2 * x + eps_ar

pd.DataFrame({"X": x, "Y": y_ar}).to_excel("autocorr_data.xlsx", index=False)

print("Файлы hetero_data.xlsx и autocorr_data.xlsx сохранены")
