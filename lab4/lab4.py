import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import openpyxl

# Скрываем предупреждения библиотек при выводе.
warnings.filterwarnings("ignore")

# Задаём округа, годы и уровень значимости для варианта 2.
FO_NAME = "ЦФО"
NB_NAME = "СЗФО"
YEARS = [2005, 2010, 2015, 2019, 2020, 2021]
YEAR_PAIR = (2010, 2021)
ALPHA = 0.01
LABEL_X = "Число врачей на 10 000 чел. населения"
# Находим папку скрипта, чтобы открыть Excel рядом с ним.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX_PATH = os.path.join(BASE_DIR, "CHISLO_DOCTORS.xlsx")
# Связываем год с индексом столбца в Python.
YEAR_COL = {y: 7 + i for i, y in enumerate(YEARS)}

# Читаем сохранённые значения ячеек листа ROSSTAT.
wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)
rows = list(wb["ROSSTAT"].iter_rows(min_row=1, max_row=104, values_only=True))

# Номера строк Excel с данными по РФ и регионам округов.
RF_ROW = 5

FO_ROWS = {
    "ЦФО": list(range(7, 25)),
    "СЗФО": [26, 27, 30, 31, 32, 33, 34, 35, 36, 37, 38],
    }

# Собираем значения показателя по регионам выбранного округа.
def get_sample(fo, year):
   """Извлекает массив значений показателя X по регионам округа fo за выбранный year."""
   # В Excel строки считаются с 1, в списке Python индексы начинаются с 0.
   return np.array([rows[r - 1][YEAR_COL[year]] for r in FO_ROWS[fo]], dtype=float)

# Получаем общероссийский показатель за указанный год.
def get_rf(year):
    """Возвращает общероссийское значение показателя X (значение по РФ) за выбранный year."""
    return float(rows[RF_ROW - 1][YEAR_COL[year]])

# Сравниваем p-значение с уровнем значимости 0,01.
def decision(p):
    """
    Принимает статистическое решение по p-value на основе уровня значимости ALPHA:
    если p-value < ALPHA, то нулевая гипотеза H0 отвергается.
    """
    return "отвергаем H0" if p < ALPHA else "нет оснований отвергнуть H0"

# =====================================================================
# П.1–2. Описательная статистика и графики
# =====================================================================
print("=" * 72)
print(f"П.1-2. Описательная статистика X ({FO_NAME}), n = {len(FO_ROWS[FO_NAME])}")
print("=" * 72)

# Для каждого года считаем описательные характеристики выборки.
desc = []
# Повторяем расчёт для каждого исследуемого года.
for year in YEARS:
    # Получаем выборку регионов ЦФО за текущий год.
    s = get_sample(FO_NAME, year)
    # Сохраняем среднее, СКО, медиану, асимметрию и эксцесс.
    desc.append({
        "Год": year,
        "Среднее": s.mean(),
        "СКО": s.std(ddof=1),
        "Медиана": np.median(s),
        "Асимметрия": stats.skew(s),
        "Эксцесс": stats.kurtosis(s),
    })

# Выводим характеристики в виде таблицы.
print(pd.DataFrame(desc).round(4).to_string(index=False))

# Создаём сетку областей для графиков.
fig, axes = plt.subplots(
    2, 3, figsize=(15, 8)
)
# Связываем каждую область графика с одним годом.
for ax, year in zip(axes.ravel(), YEARS):
    # Получаем выборку регионов ЦФО за текущий год.
    s = get_sample(FO_NAME, year)

    # Строим гистограмму плотности для данных текущего года.
    sns.histplot(
        s,
        bins=6,
        stat="density",
        color="skyblue",
        edgecolor="black",
        label="Гистограмма",
        ax=ax,
    )

    # Создаём 200 точек для гладкой нормальной кривой.
    grid = np.linspace(s.min() - s.std(), s.max() + s.std(), 200)

    # Накладываем нормальную плотность со средним и СКО выборки.
    ax.plot(grid, stats.norm.pdf(grid, s.mean(), s.std(ddof=1)), "r--", label="Нормальная кривая",)
    ax.set_title(f"{FO_NAME}, {year} г.")
    ax.set_xlabel(LABEL_X)
    ax.set_ylabel("Плотность")
    ax.legend()

# Подписываем и сохраняем рисунок с гистограммами.
fig.suptitle(f"Гистограммы показателя X, {FO_NAME}")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "hist_cfo.png"), dpi=150)
plt.show()

# Создаём сетку областей для графиков.
fig, axes = plt.subplots(
    2, 3, figsize=(15, 8)
)
# Связываем каждую область графика с одним годом.
for ax, year in zip(axes.ravel(), YEARS):
    # Получаем выборку регионов ЦФО за текущий год.
    s = get_sample(FO_NAME, year)

    # Диаграмма размаха показывает медиану, квартили и возможные выбросы.
    sns.boxplot(y=s, color="skyblue", ax=ax)

    # Добавляем горизонтальную линию среднего.
    ax.axhline(s.mean(), color="red", linestyle="--", label="Среднее")
    ax.set_title(f"{FO_NAME}, {year} г.")
    ax.set_xlabel(f"{year} г.")
    ax.set_ylabel(LABEL_X)
    ax.legend()

# Сохраняем диаграммы размаха в папку скрипта.
fig.suptitle(f"Диаграммы размаха показателя X, {FO_NAME}")
plt.tight_layout()
plt.savefig(
    os.path.join(BASE_DIR, "box_cfo.png"), dpi=150
)
plt.show()

print("\n" + "=" * 72)
print(f"П.3. Критерий Шапиро-Уилка, {FO_NAME}, альфа = {ALPHA}")
print("=" * 72)

# =====================================================================
# П.3. Проверка нормальности ЦФО
# =====================================================================
# Сохраняем результат проверки нормальности для каждого года.
normal_fo = ({})
sw_rows = []
# Повторяем расчёт для каждого исследуемого года.
for year in YEARS:

    # Шапиро — Уилк возвращает статистику W и p-значение.
    w, p = stats.shapiro(get_sample(FO_NAME, year))
    # При p > 0,01 оснований отвергнуть нормальность недостаточно.
    normal_fo[year] = p > ALPHA
    # Добавляем результаты проверки в таблицу.
    sw_rows.append({
        "Год": year,
        "W": round(w, 4),
        "p-value": round(p, 4),
        "Вывод": "нормальное" if p > ALPHA else "отлично от нормального",
    })

print(pd.DataFrame(sw_rows).to_string(index=False))

# =====================================================================
# П.4. Сравнение ЦФО и СЗФО
# =====================================================================
print("\n" + "=" * 72)
print(f"П.4. Сравнение {FO_NAME} и {NB_NAME} (независимые выборки)")
print("=" * 72)

# Повторяем расчёт для каждого исследуемого года.
for year in YEARS:
    # Берём независимые выборки регионов ЦФО и СЗФО.
    x = get_sample(FO_NAME, year)
    # Получаем значения второго округа.
    y = get_sample(NB_NAME, year)

    # Проверяем нормальность данных СЗФО.
    p_nb = stats.shapiro(y)[1]
    normal_nb = p_nb > ALPHA

    # Проверяем, что нормальность не отвергнута для обеих групп.
    both_normal = normal_fo[year] and normal_nb

    # Выбираем направление сравнения или статистический критерий.
    if both_normal:
        # Задаём направление по средним групп.
        alt = "greater" if x.mean() > y.mean() else "less"
    else:
        # В этой ветке направление выбирается по медианам.
        alt = "greater" if np.median(x) > np.median(y) else "less"
    sign = ">" if alt == "greater" else "<"

    print(f"\n--- {year} г. ---")
    print(f"H0: M({FO_NAME}) = M({NB_NAME});  H1: M({FO_NAME}) {sign} M({NB_NAME})")
    print(f"Шапиро-Уилк: {FO_NAME} - {'нормальное' if normal_fo[year] else 'не нормальное'}, "
        f"{NB_NAME} - {'нормальное' if normal_nb else 'не нормальное'} (p = {p_nb:.4f})"
    )

    # Выбираем направление сравнения или статистический критерий.
    if both_normal:

        # Тест Левена проверяет равенство дисперсий групп.
        p_lev = stats.levene(x, y)[1]
        # При p > 0,01 равенство дисперсий не отвергается.
        equal_var = p_lev > ALPHA
        print(
            f"Левен: p = {p_lev:.4f} -> дисперсии {'равны' if equal_var else 'не равны'}"
        )

        # При равных дисперсиях используем t-тест Стьюдента, иначе тест Уэлча.
        stat, p = stats.ttest_ind(x, y, equal_var=equal_var, alternative=alt)
        name = "t-критерий Стьюдента" if equal_var else "t-критерий Уэлча"
        stat_name = "t"
    else:

        # При отклонении нормальности сравниваем независимые группы по рангам.
        stat, p = stats.mannwhitneyu(x, y, alternative=alt)
        name, stat_name = "U-критерий Манна-Уитни", "U"

    print(f"Критерий: {name}; {stat_name} = {stat:.4f}; p-value = {p:.4f}")
    print(f"Решение (альфа = {ALPHA}): {decision(p)}")

# Берём два года для сравнения одних и тех же регионов.
# =====================================================================
# П.5. Сравнение ЦФО за 2010 и 2021 годы
# =====================================================================
y1, y2 = YEAR_PAIR
print("\n" + "=" * 72)
print(f"П.5. Динамика {FO_NAME}: {y1} и {y2} г. (зависимые выборки)")
print("=" * 72)

# Получаем значения ЦФО за первый год.
a1 = get_sample(FO_NAME, y1)
# Получаем значения ЦФО за второй год.
a2 = get_sample(FO_NAME, y2)
# Вычитаем значения поэлементно, чтобы получить изменение каждого региона.
diff = a2 - a1

# Проверяем нормальность парных разностей.
p_d = stats.shapiro(diff)[1]
print(
    f"H0: существенных изменений нет (M(D) = 0);  H1: M(D) != 0, D = X{y2} -"
    f" X{y1}"
)
print(
    f"Шапиро-Уилк для разностей: p = {p_d:.4f} -> "
    f"{'нормальное' if p_d > ALPHA else 'не нормальное'}"
)

# Если нормальность разностей не отвергнута, выбираем парный t-тест.
if p_d > ALPHA:
    # Парный t-тест проверяет среднее изменение.
    stat, p = stats.ttest_rel(a2, a1)
    print(f"Парный t-критерий: t = {stat:.4f}; p-value = {p:.4f}")
else:
    # Критерий Уилкоксона сравнивает парные разности по знаковым рангам.
    stat, p = stats.wilcoxon(a2, a1)
    print(f"Критерий Уилкоксона: T = {stat:.4f}; p-value = {p:.4f}")

print(f"Решение (альфа = {ALPHA}): {decision(p)}")
print(
    f"Средняя разность = {diff.mean():.3f}, медиана разностей ="
    f" {np.median(diff):.3f}"
)

# =====================================================================
# П.6. Сравнение ЦФО с РФ
# =====================================================================
print("\n" + "=" * 72)
print(f"П.6. Сравнение {FO_NAME} с РФ (одновыборочный анализ)")
print("=" * 72)

# Повторяем расчёт для каждого исследуемого года.
for year in YEARS:
    # Получаем выборку регионов ЦФО за текущий год.
    s = get_sample(FO_NAME, year)
    # Берём показатель по России как значение для сравнения.
    rf = get_rf(year)

    # Выбираем направление или критерий одновыборочной проверки.
    if normal_fo[year]:
        # Определяем направление по среднему ЦФО и значению РФ.
        alt = "greater" if s.mean() > rf else "less"
    else:
        # В этой ветке направление выбирается по медианам.
        alt = "greater" if np.median(s) > rf else "less"
    sign = ">" if alt == "greater" else "<"

    print(f"\n--- {year} г. (РФ = {rf}) ---")
    print(f"H0: M({FO_NAME}) = {rf};  H1: M({FO_NAME}) {sign} {rf}")

    # Выбираем направление или критерий одновыборочной проверки.
    if normal_fo[year]:
        # Одновыборочный t-тест сравнивает среднее с показателем РФ.
        stat, p = stats.ttest_1samp(s, rf, alternative=alt)
        print(f"Одновыборочный t-критерий: t = {stat:.4f}; p-value = {p:.4f}")
    else:

        # Проверяем разности между значениями регионов и показателем РФ.
        stat, p = stats.wilcoxon(s - rf, alternative=alt)
        print(f"Критерий Уилкоксона (1 выб.): T = {stat:.4f}; p-value = {p:.4f}")

    print(f"Решение (альфа = {ALPHA}): {decision(p)}")
