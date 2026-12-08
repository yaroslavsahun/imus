"""Параметри імітаційної моделі вантажного терміналу аеропорту.

Одиниця модельного часу: хвилина.
"""
from dataclasses import dataclass, field, asdict
import json

# Очікувана кількість вантажних рейсів за годину доби (00:00 ... 23:00).
# Вантажні рейси переважно нічні та вечірні.
AIRCRAFT_SCHEDULE = [2.0, 2.2, 2.0, 1.6, 1.2, 0.8, 0.6, 0.6, 0.8, 1.0, 1.0, 1.0,
                     1.0, 1.0, 1.0, 1.2, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.2]

# Очікувана кількість вантажівок з експортним вантажем за годину доби.
# Вантажовідправники працюють переважно вдень.
TRUCK_SCHEDULE = [1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 9,
                  9, 9, 9, 9, 8, 7, 6, 4, 3, 2, 1, 1]


@dataclass
class Params:
    # --- ресурси терміналу ---
    num_stands: int = 5            # вантажні стоянки літаків
    num_crews: int = 3             # бригади наземного обслуговування (навантажувач + тягачі)
    num_xray: int = 4              # лінії рентгенівського (безпекового) огляду
    num_docks: int = 6             # рампи для вантажівок
    warehouse_capacity: int = 400  # місткість складу імпорту, ULD

    # --- вхідні потоки ---
    aircraft_schedule: list = field(default_factory=lambda: list(AIRCRAFT_SCHEDULE))
    truck_schedule: list = field(default_factory=lambda: list(TRUCK_SCHEDULE))
    flow_multiplier: float = 1.0   # множник інтенсивності обох потоків
    uld_per_aircraft: list = field(default_factory=lambda: [[4, 0.25], [8, 0.35], [12, 0.25], [16, 0.15]])
    uld_per_truck: list = field(default_factory=lambda: [[1, 0.4], [2, 0.4], [3, 0.2]])

    # --- часи обслуговування, хв ---
    crew_setup_time: float = 10.0          # підготовка до розвантаження/завантаження борту
    handling_time_mean: float = 2.5        # розвантаження/завантаження одного ULD (нормальний)
    handling_time_std: float = 0.5
    transfer_time_min: float = 5.0         # перевезення ULD тягачем стоянка<->склад (рівномірний)
    transfer_time_max: float = 15.0
    xray_time_mean: float = 6.0            # огляд одного ULD (експоненціальний)
    dock_unload_mean: float = 8.0          # розвантаження одного ULD з вантажівки (нормальний)
    dock_unload_std: float = 2.0
    dock_load_min: float = 8.0             # видача одного ULD отримувачу (рівномірний)
    dock_load_max: float = 12.0
    pickup_delay_mean: float = 240.0       # час до прибуття отримувача за імпортним ULD (експоненціальний)
    export_deadline: float = 480.0         # макс. час від здачі експортного вантажу до вильоту

    # --- надійність ---
    xray_mttf: float = 480.0               # середнє напрацювання лінії огляду на відмову
    xray_repair_mean: float = 30.0         # середній час ремонту

    # --- прогін ---
    warmup_days: int = 1
    run_days: int = 7
    monitor_step: float = 5.0
    seed: int = 2026

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
