"""Верифікація моделі: порівняння з аналітичною моделлю M/M/c, тести чутливості."""
import math
import random
import numpy as np
import simpy

from .config import Params
from .model import CargoTerminal, run


def erlang_c(lam, mu, c):
    """Аналітичні характеристики M/M/c: ймовірність очікування, Lq, Wq, rho."""
    a = lam / mu
    rho = a / c
    s = sum(a ** k / math.factorial(k) for k in range(c))
    last = a ** c / (math.factorial(c) * (1 - rho))
    p0 = 1.0 / (s + last)
    pw = last * p0
    lq = pw * rho / (1 - rho)
    wq = lq / lam
    return {"rho": rho, "P_wait": pw, "Lq": lq, "Wq": wq, "W": wq + 1 / mu}


def simulate_mmc(lam, service_mean, c, horizon=200_000.0, warmup=5_000.0, seed=1):
    """Вироджений режим: стаціонарний пуассонівський потік ULD лише на лінії огляду
    без відмов. Використовується той самий компонент xray_check, що й у повній моделі."""
    p = Params(num_xray=c, xray_time_mean=service_mean, xray_mttf=0)
    rng = random.Random(seed)
    env = simpy.Environment()
    term = CargoTerminal(env, p, rng)
    done = []

    def uld_proc():
        u = term._new_uld("imp")
        yield from term.xray_check(u)
        if u.t_arrive >= warmup:
            done.append((u.t_xray_start - u.t_xray_in, env.now - u.t_arrive))

    def source():
        while True:
            yield env.timeout(rng.expovariate(lam))
            env.process(uld_proc())

    area = {"q": 0.0, "busy": 0.0, "last": warmup}

    def sampler():
        # точний інтеграл довжини черги за часом (оновлення кожні 0.25 хв)
        yield env.timeout(warmup)
        while True:
            q = len(term.xray.queue)
            b = term.xray.count
            yield env.timeout(0.25)
            area["q"] += q * 0.25
            area["busy"] += b * 0.25

    env.process(source())
    env.process(sampler())
    env.run(until=horizon)
    T = horizon - warmup
    wq = np.array([d[0] for d in done])
    w = np.array([d[1] for d in done])
    return {"rho": area["busy"] / T / c, "P_wait": float(np.mean(wq > 1e-9)),
            "Lq": area["q"] / T, "Wq": float(wq.mean()), "W": float(w.mean())}


def mmc_table(cases=((0.38, 6.0, 3), (0.38, 6.0, 4), (0.38, 6.0, 5), (0.60, 6.0, 4))):
    rows = []
    for lam, s, c in cases:
        an = erlang_c(lam, 1.0 / s, c)
        sims = [simulate_mmc(lam, s, c, seed=k + 1) for k in range(5)]
        sm = {k: float(np.mean([x[k] for x in sims])) for k in an}
        rows.append({"lam": lam, "s": s, "c": c, "an": an, "sim": sm})
    return rows


def sensitivity(base=None, seeds=(11, 12, 13)):
    base = base or Params()
    cases = [
        ("Базовий варіант", {}),
        ("Інтенсивність потоків ×1,2", {"flow_multiplier": 1.2}),
        ("Інтенсивність потоків ×0,8", {"flow_multiplier": 0.8}),
        ("Лінії огляду: 4 → 3", {"num_xray": 3}),
        ("Бригади: 3 → 2", {"num_crews": 2}),
        ("Без відмов обладнання", {"xray_mttf": 0}),
        ("Час огляду 6 → 7 хв", {"xray_time_mean": 7.0}),
        ("Вікно експорту 8 → 6 год", {"export_deadline": 360.0}),
    ]
    out = []
    for name, kw in cases:
        p = Params.from_dict({**base.to_dict(), **kw})
        rs = [run(p, seed=s)["summary"] for s in seeds]
        out.append((name, {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}))
    return out
