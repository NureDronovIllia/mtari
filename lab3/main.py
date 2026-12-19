"""
ЛР №3. Artificial Bee Colony для функції Розенброка (варіант 2).

  python main.py --mode demo         # один прогін classic і softmax (seed = 42), розв'язок
  python main.py --mode experiments  # серії E0–E3 по 30 прогонів, таблиці, results/summary.csv
  python main.py --mode plots        # графіки та візуалізація -> outputs/
  python main.py --mode all          # усе разом
"""

import argparse
import runpy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", choices=["demo", "experiments", "plots", "all"], default="all"
    )
    mode = ap.parse_args().mode
    if mode in ("demo", "all"):
        runpy.run_module("demo", run_name="__main__")
    if mode in ("experiments", "all"):
        runpy.run_module("experiments", run_name="__main__")
    if mode in ("plots", "all"):
        import plots

        plots.make_all()
        print("Готово. Графіки збережено в outputs/")


if __name__ == "__main__":
    main()
