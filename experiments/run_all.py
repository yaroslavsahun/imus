"""Проведення всіх обчислювальних експериментів для пояснювальної записки.

Результати: out/results.pkl, рисунки: out/fig/*.png
Запуск: .venv/bin/python -m experiments.run_all
"""
import os
import pickle
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import Params
from sim.model import run, balance_check, DAY
from sim import experiment as ex
from sim import verification as ver
from sim.plots import plot_timeseries, plot_profile, setup_style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
FIG = os.path.join(OUT, "fig")
os.makedirs(FIG, exist_ok=True)

LEVELS = {"num_crews": (2, 4), "num_xray": (3, 5), "flow_multiplier": (0.9, 1.1)}
M_REPS = 10
RUN_DAYS = 28


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    t0 = time.time()
    R = {"levels": LEVELS, "m": M_REPS, "run_days": RUN_DAYS, "params": Params().to_dict()}

    # 1. Базовий прогін
    base = run(Params(run_days=RUN_DAYS))
    R["base"] = base["summary"]
    R["base_profile"] = base["profile"]
    fig = plot_timeseries(base, days=3)
    save(fig, "timeseries.png")
    fig = plot_profile(base)
    save(fig, "profile.png")

    hist_fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(base["imp_proc"], bins=50, color="#3b6ea5", edgecolor="white")
    ax.axvline(base["imp_proc"].mean(), color="#c0392b", ls="--", label=f"середнє {base['imp_proc'].mean():.1f} хв")
    ax.set_xlabel("Час обробки імпортного ULD, хв")
    ax.set_ylabel("Кількість ULD")
    ax.legend()
    save(hist_fig, "hist_import.png")

    # 2. Вхідні потоки
    p = Params()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    h = np.arange(24)
    ax.bar(h - 0.2, p.aircraft_schedule, width=0.4, label="Вантажні рейси, од./год", color="#3b6ea5")
    ax.bar(h + 0.2, np.array(p.truck_schedule) / 4, width=0.4, label="Вантажівки (експорт), од./год ÷ 4", color="#e08e2b")
    ax.set_xticks(h)
    ax.set_xlabel("Година доби")
    ax.set_ylabel("Інтенсивність")
    ax.legend()
    save(fig, "schedule.png")

    # 3. Розігрів: середній час обробки імпорту по добах
    fig, ax = plt.subplots(figsize=(8, 3.4))
    warm = []
    for s in range(5):
        pr = Params(warmup_days=0, run_days=10)
        from sim.model import CargoTerminal  # noqa
        r = run(pr, seed=500 + s)
        warm.append(r)
    for s, r in enumerate(warm):
        # добові середні по моніторингу довжини черги на огляд
        t = r["monitor"]["t"]
        q = r["monitor"]["wh_level"]
        days = (t // DAY).astype(int)
        dm = [q[days == d].mean() for d in range(10)]
        ax.plot(range(1, 11), dm, marker="o", label=f"прогін {s + 1}")
    ax.axvspan(0.5, 1.5, color="grey", alpha=0.15, label="період розігріву")
    ax.set_xlabel("Доба моделювання")
    ax.set_ylabel("Середня заповненість складу, ULD")
    ax.legend(ncol=3, fontsize=8)
    save(fig, "warmup.png")
    R["warmup"] = [[float(r["monitor"]["wh_level"][(r["monitor"]["t"] // DAY).astype(int) == d].mean())
                    for d in range(10)] for r in warm]

    # 4. Кількість прогонів (пілотна серія)
    pilot = [run(Params(run_days=RUN_DAYS), seed=2000 + k)["summary"] for k in range(10)]
    R["pilot"] = pilot
    for key in ("import_proc_mean", "turnaround_mean"):
        n, s, t = ex.required_runs([x[key] for x in pilot], eps_rel=0.02)
        mean, half = ex.conf_int([x[key] for x in pilot])
        R[f"req_{key}"] = {"n": n, "s": s, "t": t, "mean": mean, "half": half}

    # 5. Верифікація
    R["mmc"] = ver.mmc_table()
    R["sens"] = ver.sensitivity()
    R["balance"] = balance_check(Params())
    print("verification done", time.time() - t0)

    # 6. ПФЕ
    X, Y = ex.run_pfe(LEVELS, m=M_REPS, run_days=RUN_DAYS,
                      responses=("import_proc_mean", "turnaround_mean", "offload_share",
                                 "q_xray_mean", "u_crew", "u_xray"))
    R["X"] = X
    R["Y"] = Y
    R["an_y1"] = ex.analyze(Y["import_proc_mean"])
    R["an_y2"] = ex.analyze(Y["turnaround_mean"])
    R["an_y1_ln"] = ex.analyze(np.log(Y["import_proc_mean"]))
    R["an_y2_ln"] = ex.analyze(np.log(Y["turnaround_mean"]))
    print("pfe done", time.time() - t0)

    # Головні ефекти
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    names = ["x1 (бригади)", "x2 (лінії огляду)", "x3 (інтенсивність)"]
    for ax, key, title in ((axs[0], "import_proc_mean", "y1: час обробки імпорту, хв"),
                           (axs[1], "turnaround_mean", "y2: час обороту літака, хв")):
        yb = Y[key].mean(axis=1)
        for j in range(3):
            lo = yb[X[:, j + 1] < 0].mean()
            hi = yb[X[:, j + 1] > 0].mean()
            ax.plot([-1, 1], [lo, hi], marker="o", label=names[j])
        ax.set_xticks([-1, 1])
        ax.set_xlabel("Кодований рівень фактора")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    save(fig, "effects.png")

    # Взаємодія x1·x2 для y1
    fig, ax = plt.subplots(figsize=(6, 3.6))
    yb = Y["import_proc_mean"].mean(axis=1)
    for lv2, lab in ((-1, f"лінії огляду = {LEVELS['num_xray'][0]}"), (1, f"лінії огляду = {LEVELS['num_xray'][1]}")):
        vals = [yb[(X[:, 1] == lv1) & (X[:, 2] == lv2)].mean() for lv1 in (-1, 1)]
        ax.plot(LEVELS["num_crews"], vals, marker="o", label=lab)
    ax.set_xticks(LEVELS["num_crews"])
    ax.set_xlabel("Кількість бригад")
    ax.set_ylabel("y1, хв")
    ax.legend()
    save(fig, "interaction.png")

    # 7. Залежність від кількості ліній огляду при різних бригадах (додатковий аналіз)
    grid = {}
    for c in (2, 3, 4):
        for x in (3, 4, 5, 6):
            vals = [run(Params(num_crews=c, num_xray=x, run_days=14), seed=3000 + k)["summary"] for k in range(3)]
            grid[(c, x)] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    R["grid"] = grid
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for c in (2, 3, 4):
        axs[0].plot((3, 4, 5, 6), [grid[(c, x)]["import_proc_mean"] for x in (3, 4, 5, 6)], marker="o", label=f"бригад: {c}")
        axs[1].plot((3, 4, 5, 6), [grid[(c, x)]["turnaround_mean"] for x in (3, 4, 5, 6)], marker="o", label=f"бригад: {c}")
    axs[0].set_title("Час обробки імпортного ULD, хв", fontsize=10)
    axs[1].set_title("Час обороту літака, хв", fontsize=10)
    for a in axs:
        a.set_xlabel("Кількість ліній огляду")
        a.set_xticks((3, 4, 5, 6))
        a.legend(fontsize=8)
    save(fig, "grid.png")

    with open(os.path.join(OUT, "results.pkl"), "wb") as f:
        pickle.dump(R, f)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
