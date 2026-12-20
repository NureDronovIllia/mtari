"""
ЛР №4. APF: уникнення зіткнень і подолання блокування роботів. Варіант 1 (схема А, ε = 0.05).

  python main.py --mode check        # дві самоперевірки
  python main.py --mode experiments  # частини І–ІІІ: таблиці в консолі та results/*.csv
  python main.py --mode plots        # графіки траєкторій та підсумків -> outputs/*.png
  python main.py --mode all          # усе разом
"""
import argparse

import experiments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "experiments", "plots", "all"], default="all")
    mode = ap.parse_args().mode
    if mode == "check":
        experiments.self_checks()
    if mode in ("experiments", "all"):
        experiments.main()
    if mode in ("plots", "all"):
        import plots
        plots.make_all()
        print("Готово. Графіки збережено в outputs/")


if __name__ == "__main__":
    main()
