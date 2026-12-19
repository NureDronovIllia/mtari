"""
Демонстраційний прогін PSO на функції Розенброка (d = 10) з фіксованим seed.
Виводить хід оптимізації та знайдений розв'язок (значення всіх змінних).
Запуск:  python demo.py
"""

import numpy as np
from pso import PSOConfig, pso

SEED = 42

for topo, k in [("gbest", 4), ("ring", 4)]:
    cfg = PSOConfig(
        dim=10,
        n_particles=40,
        max_iter=5000,
        topology=topo,
        ring_k=k,
        inertia="const",
        w=0.7298,
        c1=1.49618,
        c2=1.49618,
        vmax_frac=0.2,
    )
    res = pso(cfg, seed=SEED)
    label = "gbest" if topo == "gbest" else f"lbest (кільце, k={k})"
    print("=" * 72)
    print(
        f"PSO {label} | Розенброк d=10 | n=40, ω=0.7298, c1=c2=1.49618, v_max=0.2(ub-lb), seed={SEED}"
    )
    print("=" * 72)
    print(f"{'ітерація':>9} {'best-so-far f':>16} {'різноманіття рою':>18}")
    for it in [0, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 5000]:
        print(f"{it:>9} {res.history[it]:>16.6e} {res.diversity[it]:>18.4e}")
    print("-" * 72)
    print(
        f"Знайдений мінімум f(x*) = {res.best_f:.6e}   (аналітичний мінімум f = 0 у x = (1,...,1))"
    )
    print("x* = [" + ", ".join(f"{v:.5f}" for v in res.best_x) + "]")
    print(f"max |x_i - 1| = {np.max(np.abs(res.best_x - 1)):.3e}")
    print(
        f"Ітерацій: {res.n_iter}, оцінок цільової функції: {res.n_evals}, час: {res.time_s:.3f} с\n"
    )
