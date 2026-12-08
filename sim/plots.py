"""Побудова графіків результатів моделювання (використовується і GUI, і генератором звіту)."""
import numpy as np
import matplotlib.pyplot as plt

from .model import DAY


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_timeseries(res, days=3, fig=None):
    """Динаміка черг і завантаження за перші `days` діб вимірювального періоду."""
    mon = res["monitor"]
    t0 = res["t_start"]
    mask = (mon["t"] >= t0) & (mon["t"] < t0 + days * DAY)
    t = (mon["t"][mask] - t0) / 60.0
    if fig is None:
        fig = plt.figure(figsize=(9, 7))
    fig.clear()
    axs = fig.subplots(4, 1, sharex=True)
    axs[0].plot(t, mon["q_xray"][mask], color="#c0392b", lw=0.9)
    axs[0].set_ylabel("ULD")
    axs[0].set_title("Черга на лінії огляду", fontsize=9)
    axs[1].plot(t, mon["wh_level"][mask], color="#3b6ea5", lw=0.9, label="склад імпорту")
    axs[1].plot(t, mon["ready_pool"][mask], color="#e08e2b", lw=0.9, label="експорт, що чекає рейсу")
    axs[1].set_ylabel("ULD")
    axs[1].set_title("Накопичення вантажу", fontsize=9)
    axs[1].legend(fontsize=7, loc="upper right")
    axs[2].plot(t, 100 * mon["u_xray"][mask], color="#7d3c98", lw=0.8, label="лінії огляду")
    axs[2].plot(t, 100 * mon["u_crew"][mask], color="#27ae60", lw=0.8, alpha=0.8, label="бригади")
    axs[2].set_ylabel("%")
    axs[2].set_title("Завантаження ресурсів", fontsize=9)
    axs[2].legend(fontsize=7, loc="upper right")
    axs[3].plot(t, mon["q_crew"][mask], color="#27ae60", lw=0.9, label="літаки чекають бригаду")
    axs[3].plot(t, mon["q_dock"][mask], color="#7f8c8d", lw=0.9, label="вантажівки чекають рампу")
    axs[3].set_ylabel("од.")
    axs[3].set_title("Черги літаків і вантажівок", fontsize=9)
    axs[3].legend(fontsize=7, loc="upper right")
    ticks = np.arange(0, days * 24 + 1, 6)
    axs[3].set_xticks(ticks)
    axs[3].set_xticklabels([f"{int(x % 24):02d}:00" for x in ticks], fontsize=7)
    axs[3].set_xlabel("Модельний час (години доби)")
    fig.tight_layout()
    return fig


def plot_profile(res, fig=None):
    """Усереднений добовий профіль показників."""
    pr = res["profile"]
    h = np.arange(24)
    if fig is None:
        fig = plt.figure(figsize=(9, 5))
    fig.clear()
    axs = fig.subplots(2, 2)
    axs[0, 0].bar(h, pr["imp_proc"], color="#3b6ea5")
    axs[0, 0].set_title("Сер. час обробки імпортного ULD, хв", fontsize=9)
    axs[0, 1].bar(h, pr["offload"], color="#c0392b")
    axs[0, 1].set_title("Частка знятого з рейсу експорту, %", fontsize=9)
    axs[1, 0].bar(h, pr["q_xray"], color="#7d3c98")
    axs[1, 0].set_title("Сер. черга на огляд, ULD", fontsize=9)
    axs[1, 1].bar(h, pr["ready_pool"], color="#e08e2b")
    axs[1, 1].set_title("Сер. кількість експорту, що чекає рейсу, ULD", fontsize=9)
    for a in axs.flat:
        a.set_xticks(range(0, 24, 3))
        a.set_xlabel("Година доби", fontsize=8)
    fig.tight_layout()
    return fig
