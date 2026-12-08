"""Імітаційна модель вантажного терміналу аеропорту (SimPy).

Модельний час просувається від події до події (календар подій SimPy).
Одиниця часу: хвилина, t = 0 відповідає 00:00 першої доби.
"""
import random
import simpy
import numpy as np

from .config import Params

DAY = 1440.0


def fmt_time(t):
    day = int(t // DAY) + 1
    m = t % DAY
    return f"д{day} {int(m // 60):02d}:{int(m % 60):02d}"


class ULD:
    """Одиниця вантажу (Unit Load Device: авіаконтейнер або піддон)."""
    __slots__ = ("id", "kind", "t_arrive", "deadline", "t_xray_in", "t_xray_start",
                 "t_ready", "t_out", "status")

    def __init__(self, uid, kind, t_arrive, deadline=None):
        self.id = uid
        self.kind = kind            # 'imp' або 'exp'
        self.t_arrive = t_arrive
        self.deadline = deadline
        self.t_xray_in = None
        self.t_xray_start = None
        self.t_ready = None         # імпорт: розміщено на складі; експорт: готовий до завантаження
        self.t_out = None           # імпорт: видано отримувачу; експорт: завантажено в літак
        self.status = "in"          # in / shipped / offloaded / delivered


class CargoTerminal:
    def __init__(self, env, p: Params, rng: random.Random, log=None):
        self.env = env
        self.p = p
        self.rng = rng
        self.log_cb = log

        self.stands = simpy.Resource(env, capacity=p.num_stands)
        self.crews = simpy.Resource(env, capacity=p.num_crews)
        self.xray = simpy.PriorityResource(env, capacity=p.num_xray)
        self.docks = simpy.Resource(env, capacity=p.num_docks)
        self.warehouse = simpy.Container(env, capacity=p.warehouse_capacity, init=0)
        self.ready_pool = []        # експортні ULD, готові до завантаження

        self.ulds = []
        self.aircraft = []          # (t_arrive, wait_stand, wait_crew, turnaround, n_in, n_out, cap)
        self.xray_down = 0          # кількість ліній у ремонті
        self.xray_failures = 0
        self.xray_downtime = 0.0
        self.monitor = {k: [] for k in ("t", "q_stand", "q_crew", "q_xray", "q_dock",
                                        "wh_level", "ready_pool", "u_crew", "u_xray",
                                        "u_dock", "u_stand")}
        self._uid = 0

    # ---------- допоміжне ----------
    def log(self, msg):
        if self.log_cb:
            self.log_cb(f"[{fmt_time(self.env.now)}] {msg}")

    def _discrete(self, table):
        values = [v for v, _ in table]
        weights = [w for _, w in table]
        return self.rng.choices(values, weights=weights, k=1)[0]

    def _new_uld(self, kind, deadline=None):
        self._uid += 1
        u = ULD(self._uid, kind, self.env.now, deadline)
        self.ulds.append(u)
        return u

    def _handling_time(self):
        return max(0.5, self.rng.normalvariate(self.p.handling_time_mean, self.p.handling_time_std))

    def _transfer_time(self):
        return self.rng.uniform(self.p.transfer_time_min, self.p.transfer_time_max)

    # ---------- нестаціонарний пуассонівський потік (метод проріджування) ----------
    def _rate(self, schedule, t):
        hour = int((t % DAY) // 60)
        return schedule[hour] * self.p.flow_multiplier / 60.0

    def nhpp_source(self, schedule, spawn):
        lam_max = max(schedule) * self.p.flow_multiplier / 60.0
        if lam_max <= 0:
            return
        while True:
            yield self.env.timeout(self.rng.expovariate(lam_max))
            if self.rng.random() <= self._rate(schedule, self.env.now) / lam_max:
                spawn()

    # ---------- імпорт: літак ----------
    def aircraft_process(self, aid):
        p = self.p
        t0 = self.env.now
        n_in = self._discrete(p.uld_per_aircraft)
        cap_out = self._discrete(p.uld_per_aircraft)
        self.log(f"Рейс №{aid} прибув ({n_in} ULD на борту).")
        with self.stands.request() as st:
            yield st
            t_stand = self.env.now
            with self.crews.request() as cr:
                yield cr
                t_crew = self.env.now
                self.log(f"Рейс №{aid}: бригада почала розвантаження.")
                yield self.env.timeout(p.crew_setup_time)
                for _ in range(n_in):
                    yield self.env.timeout(self._handling_time())
                    u = self._new_uld("imp")
                    u.t_arrive = t0
                    self.env.process(self.import_uld_process(u))
                # завантаження експортного вантажу
                batch = self._take_export(cap_out)
                if batch:
                    yield self.env.timeout(p.crew_setup_time)
                    for u in batch:
                        yield self.env.timeout(self._handling_time())
                        u.t_out = self.env.now
                        u.status = "shipped"
                self.log(f"Рейс №{aid} відлітає: вивантажено {n_in}, завантажено {len(batch)} ULD.")
        self.aircraft.append((t0, t_stand - t0, t_crew - t_stand, self.env.now - t0,
                              n_in, len(batch), cap_out))

    def _take_export(self, cap):
        now = self.env.now
        alive = []
        for u in self.ready_pool:
            if now > u.deadline:
                u.status = "offloaded"
                u.t_out = now
                self.log(f"ULD №{u.id} знято з відправлення (прострочено).")
            else:
                alive.append(u)
        alive.sort(key=lambda u: u.deadline)   # першими вантажаться найтерміновіші
        batch, self.ready_pool = alive[:cap], alive[cap:]
        return batch

    def xray_check(self, u):
        u.t_xray_in = self.env.now
        with self.xray.request(priority=1) as rq:
            yield rq
            u.t_xray_start = self.env.now
            yield self.env.timeout(self.rng.expovariate(1.0 / self.p.xray_time_mean))

    def import_uld_process(self, u):
        p = self.p
        yield self.env.timeout(self._transfer_time())
        yield from self.xray_check(u)
        yield self.warehouse.put(1)
        u.t_ready = self.env.now
        # очікування отримувача
        yield self.env.timeout(self.rng.expovariate(1.0 / p.pickup_delay_mean))
        with self.docks.request() as d:
            yield d
            yield self.env.timeout(self.rng.uniform(p.dock_load_min, p.dock_load_max))
        yield self.warehouse.get(1)
        u.t_out = self.env.now
        u.status = "delivered"

    # ---------- експорт: вантажівка ----------
    def truck_process(self, tid):
        p = self.p
        n = self._discrete(p.uld_per_truck)
        t0 = self.env.now
        self.log(f"Вантажівка №{tid} прибула ({n} ULD на експорт).")
        with self.docks.request() as d:
            yield d
            for _ in range(n):
                yield self.env.timeout(max(1.0, self.rng.normalvariate(p.dock_unload_mean, p.dock_unload_std)))
                u = self._new_uld("exp", deadline=t0 + p.export_deadline)
                u.t_arrive = t0
                self.env.process(self.export_uld_process(u))

    def export_uld_process(self, u):
        yield self.env.timeout(self._transfer_time())
        yield from self.xray_check(u)
        u.t_ready = self.env.now
        if self.env.now > u.deadline:
            u.status = "offloaded"
            u.t_out = self.env.now
            self.log(f"ULD №{u.id} знято з відправлення (не встиг пройти огляд).")
        else:
            self.ready_pool.append(u)

    # ---------- відмови ліній огляду ----------
    def xray_failure_process(self, line):
        p = self.p
        while True:
            yield self.env.timeout(self.rng.expovariate(1.0 / p.xray_mttf))
            with self.xray.request(priority=0) as rq:
                yield rq
                repair = self.rng.expovariate(1.0 / p.xray_repair_mean)
                self.xray_failures += 1
                self.xray_down += 1
                self.log(f"!!! Відмова лінії огляду (лінія {line + 1}), ремонт {repair:.1f} хв.")
                yield self.env.timeout(repair)
                self.xray_downtime += repair
                self.xray_down -= 1
                self.log(f"Лінію огляду {line + 1} відремонтовано.")

    # ---------- моніторинг ----------
    def monitor_process(self):
        m = self.monitor
        p = self.p
        while True:
            m["t"].append(self.env.now)
            m["q_stand"].append(len(self.stands.queue))
            m["q_crew"].append(len(self.crews.queue))
            m["q_xray"].append(sum(1 for r in self.xray.queue if r.priority == 1))
            m["q_dock"].append(len(self.docks.queue))
            m["wh_level"].append(self.warehouse.level)
            m["ready_pool"].append(len(self.ready_pool))
            m["u_crew"].append(self.crews.count / p.num_crews)
            m["u_xray"].append(self.xray.count / p.num_xray)
            m["u_dock"].append(self.docks.count / p.num_docks)
            m["u_stand"].append(self.stands.count / p.num_stands)
            yield self.env.timeout(p.monitor_step)


def run(p: Params, seed=None, log=None):
    """Один прогін моделі. Повертає словник з результатами."""
    rng = random.Random(p.seed if seed is None else seed)
    env = simpy.Environment()
    term = CargoTerminal(env, p, rng, log)

    counters = {"aircraft": 0, "truck": 0}

    def spawn_aircraft():
        counters["aircraft"] += 1
        env.process(term.aircraft_process(counters["aircraft"]))

    def spawn_truck():
        counters["truck"] += 1
        env.process(term.truck_process(counters["truck"]))

    env.process(term.nhpp_source(p.aircraft_schedule, spawn_aircraft))
    env.process(term.nhpp_source(p.truck_schedule, spawn_truck))
    env.process(term.monitor_process())
    if p.xray_mttf > 0:
        for i in range(p.num_xray):
            env.process(term.xray_failure_process(i))

    t_start = p.warmup_days * DAY
    t_end = t_start + p.run_days * DAY
    env.run(until=t_end)
    return collect(term, t_start, t_end)


def collect(term: CargoTerminal, t_start, t_end):
    p = term.p
    imp = [u for u in term.ulds if u.kind == "imp" and t_start <= u.t_arrive < t_end]
    exp_ = [u for u in term.ulds if u.kind == "exp" and t_start <= u.t_arrive < t_end]

    imp_done = [u for u in imp if u.t_ready is not None]
    imp_proc = np.array([u.t_ready - u.t_arrive for u in imp_done])
    imp_xray_wait = np.array([u.t_xray_start - u.t_xray_in for u in imp_done])
    imp_deliv = np.array([u.t_out - u.t_arrive for u in imp if u.t_out is not None])

    # експорт: прострочені на кінець прогону теж вважаються знятими
    for u in exp_:
        if u.status == "in" and t_end > u.deadline:
            u.status = "offloaded"
    exp_resolved = [u for u in exp_ if u.status in ("shipped", "offloaded")]
    exp_shipped = [u for u in exp_resolved if u.status == "shipped"]
    n_off = len(exp_resolved) - len(exp_shipped)
    offload_share = 100.0 * n_off / len(exp_resolved) if exp_resolved else 0.0
    exp_proc = np.array([u.t_ready - u.t_arrive for u in exp_ if u.t_ready is not None])
    exp_total = np.array([u.t_out - u.t_arrive for u in exp_shipped])
    exp_xray_wait = np.array([u.t_xray_start - u.t_xray_in for u in exp_ if u.t_xray_start is not None])

    ac = [a for a in term.aircraft if t_start <= a[0] < t_end]
    ac = np.array(ac) if ac else np.zeros((0, 7))

    mon = {k: np.array(v) for k, v in term.monitor.items()}
    mask = (mon["t"] >= t_start) & (mon["t"] < t_end)
    mw = {k: v[mask] for k, v in mon.items()}

    # профіль по годинах доби
    hours = np.arange(24)
    imp_hour = np.array([int((u.t_arrive % DAY) // 60) for u in imp_done])
    prof_imp = np.array([imp_proc[imp_hour == h].mean() if np.any(imp_hour == h) else np.nan for h in hours])
    exp_hour = np.array([int((u.t_arrive % DAY) // 60) for u in exp_resolved])
    exp_off = np.array([u.status == "offloaded" for u in exp_resolved])
    prof_off = np.array([100 * exp_off[exp_hour == h].mean() if np.any(exp_hour == h) else np.nan for h in hours])
    mon_hour = ((mw["t"] % DAY) // 60).astype(int)
    prof_qx = np.array([mw["q_xray"][mon_hour == h].mean() for h in hours])
    prof_pool = np.array([mw["ready_pool"][mon_hour == h].mean() for h in hours])
    prof_ucrew = np.array([mw["u_crew"][mon_hour == h].mean() for h in hours])

    def safe(f, a):
        return float(f(a)) if len(a) else 0.0

    total_arr_uld = len(imp) + len(exp_)
    summary = {
        "aircraft": int(len(ac)),
        "trucks_uld": len(exp_),
        "import_uld": len(imp),
        "import_processed": len(imp_done),
        "import_proc_mean": safe(np.mean, imp_proc),
        "import_proc_max": safe(np.max, imp_proc),
        "import_deliv_mean": safe(np.mean, imp_deliv),
        "export_uld": len(exp_),
        "export_shipped": len(exp_shipped),
        "export_offloaded": n_off,
        "offload_share": offload_share,
        "export_proc_mean": safe(np.mean, exp_proc),
        "export_total_mean": safe(np.mean, exp_total),
        "xray_wait_mean": safe(np.mean, np.concatenate([imp_xray_wait, exp_xray_wait])),
        "stand_wait_mean": safe(np.mean, ac[:, 1]) if len(ac) else 0.0,
        "crew_wait_mean": safe(np.mean, ac[:, 2]) if len(ac) else 0.0,
        "turnaround_mean": safe(np.mean, ac[:, 3]) if len(ac) else 0.0,
        "turnaround_max": safe(np.max, ac[:, 3]) if len(ac) else 0.0,
        "q_xray_mean": safe(np.mean, mw["q_xray"]),
        "q_xray_max": safe(np.max, mw["q_xray"]),
        "q_crew_mean": safe(np.mean, mw["q_crew"]),
        "q_stand_mean": safe(np.mean, mw["q_stand"]),
        "q_dock_mean": safe(np.mean, mw["q_dock"]),
        "wh_mean": safe(np.mean, mw["wh_level"]),
        "wh_max": safe(np.max, mw["wh_level"]),
        "u_crew": safe(np.mean, mw["u_crew"]),
        "u_xray": safe(np.mean, mw["u_xray"]),
        "u_dock": safe(np.mean, mw["u_dock"]),
        "u_stand": safe(np.mean, mw["u_stand"]),
        "xray_failures": term.xray_failures,
        "total_uld": total_arr_uld,
    }
    return {
        "summary": summary,
        "monitor": mon,
        "t_start": t_start,
        "t_end": t_end,
        "profile": {"imp_proc": prof_imp, "offload": prof_off, "q_xray": prof_qx,
                    "ready_pool": prof_pool, "u_crew": prof_ucrew},
        "imp_proc": imp_proc,
        "exp_total": exp_total,
    }


def balance_check(p: Params, seed=None):
    """Перевірка балансу потоків ULD: надійшло = завершено + у системі."""
    rng = random.Random(p.seed if seed is None else seed)
    env = simpy.Environment()
    term = CargoTerminal(env, p, rng)
    c = {"a": 0, "t": 0}

    def sa():
        c["a"] += 1
        env.process(term.aircraft_process(c["a"]))

    def st():
        c["t"] += 1
        env.process(term.truck_process(c["t"]))

    env.process(term.nhpp_source(p.aircraft_schedule, sa))
    env.process(term.nhpp_source(p.truck_schedule, st))
    env.process(term.monitor_process())
    env.run(until=(p.warmup_days + p.run_days) * DAY)
    ulds = term.ulds
    res = {
        "created": len(ulds),
        "imp_delivered": sum(u.status == "delivered" for u in ulds),
        "exp_shipped": sum(u.status == "shipped" for u in ulds),
        "exp_offloaded": sum(u.status == "offloaded" for u in ulds),
        "in_system": sum(u.status == "in" for u in ulds),
        "wh_level": term.warehouse.level,
        "imp_in_wh": sum(1 for u in ulds if u.kind == "imp" and u.t_ready is not None and u.t_out is None),
        "exp_ready": len(term.ready_pool),
    }
    return res
