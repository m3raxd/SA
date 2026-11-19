import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05
TRUE_B0, TRUE_B1 = 10, 2


def fit(X, y, w=None, robust=False):
    """МНК (w=None), ВМНК (w - веса = 1/дисперсия ошибки), robust=True -> HC1."""
    n, k = X.shape
    sw = np.ones(n) if w is None else np.sqrt(w)
    Xs, ys = X * sw[:, None], y * sw           # преобразованная модель
    XtXi = np.linalg.inv(Xs.T @ Xs)
    b = XtXi @ Xs.T @ ys
    u = ys - Xs @ b                            # (взвешенные) остатки
    rss = u @ u
    if robust:                                 # HC1, как в Gretl по умолчанию
        meat = (Xs * u[:, None]).T @ (Xs * u[:, None])
        cov = n / (n - k) * XtXi @ meat @ XtXi
    else:
        cov = rss / (n - k) * XtXi
    se = np.sqrt(np.diag(cov))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    tc = stats.t.ppf(1 - ALPHA / 2, n - k)
    ybar = np.average(y, weights=None if w is None else w)
    tss = np.sum((np.ones(n) if w is None else w) * (y - ybar) ** 2)
    return dict(b=b, se=se, t=t, p=p, lo=b - tc * se, hi=b + tc * se,
                e=y - X @ b, u=u, rss=rss, r2=1 - rss / tss, n=n, k=k)


def breusch_pagan(Xs, u):
    """Бреуш-Паган (вариант Кёнкера, как в Gretl): LM = n * R^2 для u^2 на регрессорах."""
    g = u ** 2
    r = fit(Xs, g)
    lm = len(g) * r["r2"]
    return lm, stats.chi2.sf(lm, Xs.shape[1] - 1)


def durbin_watson(e):
    return np.sum(np.diff(e) ** 2) / np.sum(e ** 2)


def run():
    out = {}
    # ---------- 7.2-7.4: гетероскедастичность ----------
    h = pd.read_excel(os.path.join(BASE_DIR, "hetero_data.xlsx"))
    x, y = h["X"].values.astype(float), h["Y"].values
    X = np.column_stack([np.ones(len(x)), x])

    ols = fit(X, y)                                   # 7.2
    out["bp_ols"] = breusch_pagan(X, ols["e"])
    rob = fit(X, y, robust=True)                      # 7.3
    wls = fit(X, y, w=1 / x ** 2)                     # 7.4: Var(eps_i) ~ X_i^2
    out["bp_wls"] = breusch_pagan(X * (1 / x)[:, None], wls["u"])
    out.update(x=x, y=y, ols=ols, rob=rob, wls=wls)

    # ---------- 7.6: автокорреляция ----------
    a = pd.read_excel(os.path.join(BASE_DIR, "autocorr_data.xlsx"))
    xa, ya = a["X"].values.astype(float), a["Y"].values
    Xa = np.column_stack([np.ones(len(xa)), xa])
    ols_a = fit(Xa, ya)
    e = ols_a["e"]
    out.update(xa=xa, ya=ya, ols_a=ols_a, dw=durbin_watson(e),
               r1=np.sum(e[1:] * e[:-1]) / np.sum(e ** 2))
    return out


def make_plots(r):
    plt.rcParams["font.family"] = "DejaVu Sans"
    green = dict(facecolors="none", edgecolors="#3d9b7b", linewidths=1.3, s=36)
    x, y = r["x"], r["y"]

    # Рис. 7.1: данные и прямые
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax.scatter(x, y, **green, label="Наблюдения")
    ax.plot(x, TRUE_B0 + TRUE_B1 * x, "--", color="#888888", label="Истинная прямая Y = 10 + 2X")
    ax.plot(x, r["ols"]["b"][0] + r["ols"]["b"][1] * x, color="#d1495b", label="МНК")
    ax.plot(x, r["wls"]["b"][0] + r["wls"]["b"][1] * x, color="#2e6fbb", label="ВМНК")
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title("Данные с гетероскедастичностью и оценённые прямые", fontsize=11)
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(BASE_DIR, "fig7_1.png")); plt.close(fig)

    # Рис. 7.2: остатки МНК и взвешенные остатки ВМНК
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=200)
    axes[0].scatter(x, r["ols"]["e"], **green)
    axes[0].set_title("Остатки МНК", fontsize=11); axes[0].set_ylabel("Остатки")
    axes[1].scatter(x, r["wls"]["u"], **green)
    axes[1].set_title("Взвешенные остатки ВМНК", fontsize=11); axes[1].set_ylabel("Взвешенные остатки")
    for ax in axes:
        ax.axhline(0, color="#777777", linestyle=":", linewidth=1)
        ax.set_xlabel("X"); ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(BASE_DIR, "fig7_2.png")); plt.close(fig)

    # Рис. 7.3: остатки AR(1)-модели
    e = r["ols_a"]["e"]; t = np.arange(1, len(e) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=200)
    axes[0].plot(t, e, color="#3d9b7b", marker="o", markerfacecolor="none", linewidth=1)
    axes[0].axhline(0, color="#777777", linestyle=":", linewidth=1)
    axes[0].set_title("Остатки по номеру наблюдения", fontsize=11)
    axes[0].set_xlabel("t"); axes[0].set_ylabel("Остатки")
    axes[1].scatter(e[:-1], e[1:], **green)
    axes[1].set_title("Остаток $e_t$ против $e_{t-1}$", fontsize=11)
    axes[1].set_xlabel("$e_{t-1}$"); axes[1].set_ylabel("$e_t$")
    for ax in axes: ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(BASE_DIR, "fig7_3.png")); plt.close(fig)


def show(name, m, names=("const", "X")):
    print(f"\n{name}: R^2 = {m['r2']:.4f}, RSS = {m['rss']:.2f}")
    for i, nm in enumerate(names):
        print(f"  {nm:<6} b = {m['b'][i]:9.4f}  se = {m['se'][i]:8.4f}  t = {m['t'][i]:8.3f}  "
              f"p = {m['p'][i]:.4g}  95% ДИ [{m['lo'][i]:.4f}; {m['hi'][i]:.4f}]")


if __name__ == "__main__":
    r = run()
    print("=== 7.2: МНК, данные с гетероскедастичностью ===")
    show("МНК", r["ols"])
    print(f"Бреуш-Паган: LM = {r['bp_ols'][0]:.4f}, p = {r['bp_ols'][1]:.4f}")
    print("\n=== 7.3: робастные стандартные ошибки (HC1) ===")
    show("МНК + HC1", r["rob"])
    print("\n=== 7.4: ВМНК, веса w = 1/X^2 ===")
    show("ВМНК", r["wls"])
    print(f"Бреуш-Паган после ВМНК: LM = {r['bp_wls'][0]:.4f}, p = {r['bp_wls'][1]:.4f}")
    print("\n=== 7.6: МНК, данные с AR(1)-ошибками ===")
    show("МНК", r["ols_a"])
    print(f"Дарбин-Уотсон: DW = {r['dw']:.4f}; r1 остатков = {r['r1']:.4f}; "
          f"оценка rho ~ 1 - DW/2 = {1 - r['dw'] / 2:.4f}")
    make_plots(r)
