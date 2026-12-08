"""Точка входу: запуск графічного інтерфейсу моделі.

Запуск:   .venv/bin/python main.py
Без GUI:  .venv/bin/python main.py --cli
"""
import sys


def cli():
    from sim.config import Params
    from sim.model import run
    s = run(Params())["summary"]
    for k, v in s.items():
        print(f"{k:22s} {v:.3f}" if isinstance(v, float) else f"{k:22s} {v}")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        cli()
    else:
        from gui.app import main
        shot = sys.argv[sys.argv.index("--shot") + 1] if "--shot" in sys.argv else None
        main(autorun="--autorun" in sys.argv or bool(shot), shot=shot)
