"""Повний факторний експеримент 2^3 та статистична обробка його результатів."""
import itertools
import numpy as np
from scipy import stats as st

from .config import Params
from .model import run

ALPHA = 0.05

# кодовані стовпці матриці планування: x0, x1, x2, x3, x1x2, x1x3, x2x3, x1x2x3
COLUMNS = ["x0", "x1", "x2", "x3", "x1x2", "x1x3", "x2x3", "x1x2x3"]


def design_matrix():
    """Матриця ПФЕ 2^3 у стандартному порядку (x1 чергується найчастіше)."""
    rows = []
    for x3, x2, x1 in itertools.product((-1, 1), repeat=3):
        rows.append([1, x1, x2, x3, x1 * x2, x1 * x3, x2 * x3, x1 * x2 * x3])
    return np.array(rows)


def cochran_critical(N, f, alpha=ALPHA):
    F = st.f.ppf(1 - alpha / N, f, (N - 1) * f)
    return F / (F + N - 1)


def analyze(Y, X=None, alpha=ALPHA):
    """Y: матриця N x m результатів повторних прогонів."""
    X = design_matrix() if X is None else X
    N, m = Y.shape
    ybar = Y.mean(axis=1)
    s2 = Y.var(axis=1, ddof=1)
    f1 = m - 1
    G = s2.max() / s2.sum()
    G_cr = cochran_critical(N, f1, alpha)

    b = X.T @ ybar / N
    s2_y = s2.mean()                      # дисперсія відтворюваності
    f_y = N * (m - 1)
    s_b = np.sqrt(s2_y / (N * m))
    t = np.abs(b) / s_b
    t_cr = st.t.ppf(1 - alpha / 2, f_y)
    signif = t > t_cr
    d = int(signif.sum())
    b_sig = np.where(signif, b, 0.0)
    yhat = X @ b_sig
    f_ad = N - d
    if f_ad > 0:
        s2_ad = m * np.sum((yhat - ybar) ** 2) / f_ad
        F = s2_ad / s2_y
        F_cr = st.f.ppf(1 - alpha, f_ad, f_y)
        adequate = bool(F <= F_cr)
    else:
        s2_ad = F = F_cr = float("nan")
        adequate = True
    # консервативна перевірка значущості (на випадок неоднорідності дисперсій):
    # похибка коефіцієнтів оцінюється за найбільшою з построкових дисперсій
    s_b_max = np.sqrt(s2.max() / (N * m))
    t_cr_max = st.t.ppf(1 - alpha / 2, m - 1)
    signif_cons = np.abs(b) / s_b_max > t_cr_max
    return {
        "N": N, "m": m, "ybar": ybar, "s2": s2, "G": G, "G_cr": G_cr, "homog": bool(G < G_cr),
        "s_b_max": s_b_max, "t_cr_max": t_cr_max, "signif_cons": signif_cons,
        "b": b, "s2_y": s2_y, "s_b": s_b, "t": t, "t_cr": t_cr, "signif": signif, "d": d,
        "yhat": yhat, "f_ad": f_ad, "f_y": f_y, "s2_ad": s2_ad, "F": F, "F_cr": F_cr,
        "adequate": adequate,
    }


def adequacy(an, mask, X=None, alpha=ALPHA):
    """Перевірка адекватності рівняння, що містить лише коефіцієнти з маски mask."""
    X = design_matrix() if X is None else X
    N, m = an["N"], an["m"]
    b = np.where(mask, an["b"], 0.0)
    yhat = X @ b
    d = int(mask.sum())
    f_ad = N - d
    s2_ad = m * np.sum((yhat - an["ybar"]) ** 2) / f_ad
    F = s2_ad / an["s2_y"]
    F_cr = st.f.ppf(1 - alpha, f_ad, an["f_y"])
    return {"d": d, "f_ad": f_ad, "s2_ad": s2_ad, "F": F, "F_cr": F_cr, "yhat": yhat, "adequate": bool(F <= F_cr)}


def run_pfe(levels, m=8, base=None, run_days=14, responses=("import_proc_mean", "turnaround_mean"),
            seed0=1000, progress=None):
    """levels: {'num_crews': (lo, hi), 'num_xray': (lo, hi), 'flow_multiplier': (lo, hi)}"""
    base = base or Params()
    names = list(levels.keys())
    X = design_matrix()
    N = X.shape[0]
    Y = {r: np.zeros((N, m)) for r in responses}
    for i in range(N):
        kw = {}
        for j, nm in enumerate(names):
            lo, hi = levels[nm]
            kw[nm] = hi if X[i, j + 1] > 0 else lo
        p = Params.from_dict({**base.to_dict(), **kw, "run_days": run_days})
        for k in range(m):
            s = run(p, seed=seed0 + 97 * k)["summary"]   # спільні випадкові числа для всіх точок плану
            for r in responses:
                Y[r][i, k] = s[r]
            if progress:
                progress(i, k)
    return X, Y


def required_runs(sample, eps_rel=0.05, alpha=ALPHA):
    """Кількість прогонів для оцінки середнього з відносною точністю eps_rel."""
    sample = np.asarray(sample)
    n0 = len(sample)
    s = sample.std(ddof=1)
    t = st.t.ppf(1 - alpha / 2, n0 - 1)
    eps = eps_rel * sample.mean()
    return int(np.ceil((t * s / eps) ** 2)), s, t


def conf_int(sample, alpha=ALPHA):
    sample = np.asarray(sample)
    n = len(sample)
    mean = sample.mean()
    half = st.t.ppf(1 - alpha / 2, n - 1) * sample.std(ddof=1) / np.sqrt(n)
    return mean, half
