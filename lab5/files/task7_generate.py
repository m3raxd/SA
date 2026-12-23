from pathlib import Path

import numpy as np
import pandas as pd

# 7.1. Генерация данных с гетероскедастичностью.
BASE_DIR = Path(__file__).resolve().parent
rng = np.random.RandomState(42)  # Фиксируем генератор для повторяемости.
n = 50
x = np.arange(1, n + 1)

k = 0.5
sigma = k * x  # Стандартное отклонение ошибки растёт вместе с X.
eps = rng.normal(loc=0, scale=sigma)
y = 10 + 2 * x + eps  # Линейная зависимость со случайной ошибкой.

pd.DataFrame({"X": x, "Y": y}).to_excel(BASE_DIR / "hetero_data.xlsx", index=False)
print("Данные сохранены в hetero_data.xlsx")
