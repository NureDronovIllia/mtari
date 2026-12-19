"""
Демонстраційний прогін ABC на функції Розенброка (d = 10) з фіксованим seed.
Виводить хід оптимізації та знайдений розв'язок (значення всіх змінних).
Запуск:  python demo.py
"""

import numpy as np
from abc_alg import ABCConfig, abc

SEED = 42

for prob, alpha, label in [
    ("classic", 0.0, "класичні ймовірності p_i = fit_i / Σfit"),
    ("softmax", 3.0, "softmax-ймовірності, α = 3"),
]:
    cfg = ABCConfig(
        dim=10,
        n_bees=80,
        onlooker_share=0.5,
        limit=400,
        prob=prob,
        alpha=alpha,
        max_evals=200_000,
    )
    res = abc(cfg, seed=SEED)
    print("=" * 78)
    print(f"ABC | {label} | Розенброк d=10")
    print(
        f"SN={cfg.SN} employed, {cfg.n_onlookers} onlooker, limit={cfg.limit}, бюджет={cfg.max_evals} оцінок, seed={SEED}"
    )
    print("=" * 78)
    print(f"{'ітерація':>9} {'оцінок f':>10} {'best-so-far f':>16}")
    for it in [0, 10, 50, 100, 250, 500, 1000, 1500, 2000, res.n_iter]:
        print(f"{it:>9} {res.evals_hist[it]:>10} {res.history[it]:>16.6e}")
    print("-" * 78)
    print(
        f"Знайдений мінімум f(x*) = {res.best_f:.6e}   (аналітичний мінімум f = 0 у x = (1,...,1))"
    )
    print("x* = [" + ", ".join(f"{v:.5f}" for v in res.best_x) + "]")
    print(f"max |x_i - 1| = {np.max(np.abs(res.best_x - 1)):.3e}")
    print(
        f"Ітерацій: {res.n_iter}, оцінок: {res.n_evals}, scout-подій: {res.n_scouts}, "
        f"критерій зупинки: {res.stop_reason}, час: {res.time_s:.3f} с\n"
    )
