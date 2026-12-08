"""Графічний інтерфейс імітаційної моделі вантажного терміналу аеропорту (Tkinter)."""
import queue
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sim.config import Params
from sim.model import run
from sim.plots import plot_timeseries, plot_profile, setup_style

FIELDS = {
    "Ресурси": [
        ("num_stands", "Вантажні стоянки, S", int),
        ("num_crews", "Бригади обслуговування, C", int),
        ("num_xray", "Лінії огляду, X", int),
        ("num_docks", "Вантажні рампи, D", int),
        ("warehouse_capacity", "Місткість складу, ULD", int),
    ],
    "Часи": [
        ("crew_setup_time", "Підготовка борту, хв", float),
        ("handling_time_mean", "Обробка 1 ULD бригадою (сер.), хв", float),
        ("handling_time_std", "  ст. відхилення, хв", float),
        ("transfer_time_min", "Перевезення: мін., хв", float),
        ("transfer_time_max", "Перевезення: макс., хв", float),
        ("xray_time_mean", "Огляд 1 ULD (сер.), хв", float),
        ("dock_unload_mean", "Розвантаження вантажівки, хв/ULD", float),
        ("pickup_delay_mean", "Очікування отримувача (сер.), хв", float),
        ("export_deadline", "Вікно експорту Tд, хв", float),
    ],
    "Відмови": [
        ("xray_mttf", "Напрацювання на відмову, хв (0 = без відмов)", float),
        ("xray_repair_mean", "Середній час ремонту, хв", float),
    ],
    "Прогін": [
        ("flow_multiplier", "Множник інтенсивності потоків", float),
        ("warmup_days", "Розігрів, діб", int),
        ("run_days", "Тривалість вимірювання, діб", int),
        ("seed", "Зерно генератора", int),
    ],
}

STATS = [
    ("aircraft", "Обслуговано рейсів", "{:.0f}"),
    ("import_uld", "Імпорт, ULD", "{:.0f}"),
    ("export_uld", "Експорт, ULD", "{:.0f}"),
    ("import_proc_mean", "Сер. час обробки імпорту, хв", "{:.1f}"),
    ("import_proc_max", "Макс. час обробки імпорту, хв", "{:.1f}"),
    ("turnaround_mean", "Сер. час обороту літака, хв", "{:.1f}"),
    ("offload_share", "Знято з рейсу, %", "{:.2f}"),
    ("export_offloaded", "Знято з рейсу, ULD", "{:.0f}"),
    ("xray_wait_mean", "Сер. очікування огляду, хв", "{:.2f}"),
    ("q_xray_mean", "Сер. черга на огляд, ULD", "{:.2f}"),
    ("wh_max", "Макс. заповненість складу", "{:.0f}"),
    ("u_crew", "Завантаж. бригад", "{:.0%}"),
    ("u_xray", "Завантаж. ліній огляду", "{:.0%}"),
    ("u_dock", "Завантаж. рамп", "{:.0%}"),
    ("xray_failures", "Відмов ліній огляду", "{:.0f}"),
]


class App:
    def __init__(self, root):
        self.root = root
        root.title("Імітаційна модель вантажообігу аеропорту")
        root.geometry("1400x900")
        setup_style()
        self.logq = queue.Queue()
        self.widgets = {}
        self.sched_a, self.sched_t = [], []

        left = ttk.Frame(root, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        right = ttk.Frame(root, padding=8)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        nb = ttk.Notebook(left)
        nb.pack(fill=tk.BOTH, expand=True)
        p = Params()
        for tab, fields in FIELDS.items():
            fr = ttk.Frame(nb, padding=8)
            nb.add(fr, text=tab)
            for i, (key, label, _) in enumerate(fields):
                ttk.Label(fr, text=label).grid(row=i, column=0, sticky="w", pady=2)
                e = ttk.Entry(fr, width=9)
                e.insert(0, str(getattr(p, key)))
                e.grid(row=i, column=1, padx=4)
                self.widgets[key] = e
        fr = ttk.Frame(nb, padding=8)
        nb.add(fr, text="Розклад")
        ttk.Label(fr, text="Год").grid(row=0, column=0)
        ttk.Label(fr, text="Рейсів/год").grid(row=0, column=1)
        ttk.Label(fr, text="Вантажівок/год").grid(row=0, column=2)
        for h in range(24):
            ttk.Label(fr, text=f"{h:02d}").grid(row=h + 1, column=0)
            a = ttk.Entry(fr, width=6)
            a.insert(0, str(p.aircraft_schedule[h]))
            a.grid(row=h + 1, column=1)
            t = ttk.Entry(fr, width=6)
            t.insert(0, str(p.truck_schedule[h]))
            t.grid(row=h + 1, column=2)
            self.sched_a.append(a)
            self.sched_t.append(t)

        bf = ttk.Frame(left)
        bf.pack(fill=tk.X, pady=6)
        ttk.Button(bf, text="Завантажити JSON", command=self.load).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(bf, text="Зберегти JSON", command=self.save).pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.run_btn = ttk.Button(left, text="Запустити моделювання", command=self.start)
        self.run_btn.pack(fill=tk.X, pady=4)
        self.status = ttk.Label(left, text="Готово до роботи")
        self.status.pack()

        self.stats_frame = ttk.LabelFrame(right, text="Результати моделювання", padding=8)
        self.stats_frame.pack(fill=tk.X)
        self.stat_labels = {}
        for i, (key, label, _) in enumerate(STATS):
            r, c = divmod(i, 3)
            ttk.Label(self.stats_frame, text=label + ":", font=("Helvetica", 11, "bold")).grid(
                row=r, column=2 * c, sticky="w", padx=(0, 4))
            v = ttk.Label(self.stats_frame, text="-", width=10)
            v.grid(row=r, column=2 * c + 1, sticky="w", padx=(0, 18))
            self.stat_labels[key] = v

        rnb = ttk.Notebook(right)
        rnb.pack(fill=tk.BOTH, expand=True, pady=6)
        self.figs = {}
        for name in ("Динаміка", "Добовий профіль"):
            fr = ttk.Frame(rnb)
            rnb.add(fr, text=name)
            fig = plt.Figure(figsize=(9, 6))
            cv = FigureCanvasTkAgg(fig, master=fr)
            cv.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.figs[name] = (fig, cv)
        fr = ttk.Frame(rnb)
        rnb.add(fr, text="Журнал подій")
        self.log = scrolledtext.ScrolledText(fr, font=("Menlo", 10), state="disabled")
        self.log.pack(fill=tk.BOTH, expand=True)

    def params(self):
        d = Params().to_dict()
        for fields in FIELDS.values():
            for key, _, typ in fields:
                d[key] = typ(self.widgets[key].get().replace(",", "."))
        d["aircraft_schedule"] = [float(e.get().replace(",", ".")) for e in self.sched_a]
        d["truck_schedule"] = [float(e.get().replace(",", ".")) for e in self.sched_t]
        return Params.from_dict(d)

    def set_params(self, p):
        for key, e in self.widgets.items():
            e.delete(0, tk.END)
            e.insert(0, str(getattr(p, key)))
        for lst, vals in ((self.sched_a, p.aircraft_schedule), (self.sched_t, p.truck_schedule)):
            for e, v in zip(lst, vals):
                e.delete(0, tk.END)
                e.insert(0, str(v))

    def load(self):
        f = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if f:
            try:
                self.set_params(Params.load(f))
            except Exception as ex:
                messagebox.showerror("Помилка", str(ex))

    def save(self):
        f = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if f:
            self.params().save(f)

    def start(self):
        try:
            p = self.params()
        except ValueError as ex:
            messagebox.showerror("Некоректні параметри", str(ex))
            return
        self.run_btn.config(state=tk.DISABLED)
        self.status.config(text="Моделювання триває…")
        self.log.config(state="normal")
        self.log.delete("1.0", tk.END)
        self.log.config(state="disabled")
        threading.Thread(target=self._worker, args=(p,), daemon=True).start()

    def _worker(self, p):
        lines = []
        try:
            res = run(p, log=lines.append)
        except Exception as ex:
            self.root.after(0, lambda: (messagebox.showerror("Помилка", str(ex)), self._done("Помилка")))
            return
        # у журнал виводимо першу добу вимірювального періоду та всі відмови
        self.root.after(0, self._show, res, lines)

    def _show(self, res, lines):
        s = res["summary"]
        for key, _, fmt in STATS:
            self.stat_labels[key].config(text=fmt.format(s[key]))
        fig, cv = self.figs["Динаміка"]
        plot_timeseries(res, days=3, fig=fig)
        cv.draw()
        fig, cv = self.figs["Добовий профіль"]
        plot_profile(res, fig=fig)
        cv.draw()
        self.log.config(state="normal")
        self.log.insert(tk.END, "\n".join(lines[:20000]))
        if len(lines) > 20000:
            self.log.insert(tk.END, f"\n… показано 20000 з {len(lines)} записів")
        self.log.config(state="disabled")
        self._done(f"Завершено: {len(lines)} подій у журналі")

    def _done(self, msg):
        self.run_btn.config(state=tk.NORMAL)
        self.status.config(text=msg)


def main(autorun=False, shot=None):
    root = tk.Tk()
    app = App(root)
    if autorun:
        root.after(500, app.start)
    if shot:
        # службовий режим: зберегти знімок вікна для пояснювальної записки
        def grab():
            if str(app.run_btn["state"]) == "disabled":
                root.after(500, grab)
                return
            root.update()
            import subprocess
            x, y = root.winfo_rootx(), root.winfo_rooty()
            w, h = root.winfo_width(), root.winfo_height()
            subprocess.run(["screencapture", "-x", "-R", f"{x},{y},{w},{h}", shot])
            root.destroy()
        root.after(3000, grab)
    root.mainloop()


if __name__ == "__main__":
    main()
