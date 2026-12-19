"""
Серії експериментів для ЛР №2 (варіант 2, Розенброк d = 10).
Запуск:  python experiments.py
Результати: results/*.csv, results/*.npz, вивід у консоль.
"""

import csv
import os
from dataclasses import replace

import numpy as np
from pso import PSOConfig, pso

N_RUNS = 30  # кількість незалежних прогонів (seed = 0..29)
SEEDS = list(range(N_RUNS))
LOCAL_TRAP = 1.0  # f > 1 => прогін застряг поза околом глобального мінімуму
OUT = "results"
os.makedirs(OUT, exist_ok=True)

# Базова конфігурація: ω = 0.7298, c1 = c2 = 1.49618 (параметри Clerc–Kennedy у формі з інерцією)
BASE = PSOConfig(
    dim=10,
    n_particles=40,
    max_iter=5000,
    inertia="const",
    w=0.7298,
    c1=1.49618,
    c2=1.49618,
    vmax_frac=0.2,
)

EXPERIMENTS = {
    # E1: топологія сусідства (основне завдання варіанта)
    "E1": {
        "gbest": replace(BASE, topology="gbest"),
        "lbest ring k=2": replace(BASE, topology="ring", ring_k=2),
        "lbest ring k=4": replace(BASE, topology="ring", ring_k=4),
    },
    # E2: схема інерції x топологія (c1 = c2 = 1.5)
    "E2": {
        f"{topo} | w={name}": replace(
            BASE, topology=t, ring_k=4, inertia=inert, w=0.7, c1=1.5, c2=1.5
        )
        for topo, t in [("gbest", "gbest"), ("ring4", "ring")]
        for name, inert in [
            ("0.7", "const"),
            ("0.9->0.4", "linear"),
            ("U[0.4,0.9]", "random"),
        ]
    },
    # E3: ініціалізація далеко від оптимуму: x_i ∈ [-2.048, -1]
    "E3": {
        "gbest | init far": replace(
            BASE, topology="gbest", init_lb=-2.048, init_ub=-1.0
        ),
        "ring4 | init far": replace(
            BASE, topology="ring", ring_k=4, init_lb=-2.048, init_ub=-1.0
        ),
    },
}


def summarize(name, runs):
    f = np.array([r.best_f for r in runs])
    t = np.array([r.time_s for r in runs])
    it2 = [r.iters_to[1e-2] for r in runs]
    reached = [x for x in it2 if x is not None]
    return {
        "config": name,
        "best": f.min(),
        "median": np.median(f),
        "mean": f.mean(),
        "std": f.std(ddof=1),
        "worst": f.max(),
        "trapped": int((f > LOCAL_TRAP).sum()),
        "succ_1e-2": len(reached),
        "iter_to_1e-2": np.mean(reached) if reached else float("nan"),
        "evals": int(np.mean([r.n_evals for r in runs])),
        "time_s": t.mean(),
    }


def print_table(title, rows):
    print("\n" + "=" * 126)
    print(title)
    print("=" * 126)
    hdr = (
        f"{'Конфігурація':<26}{'best':>11}{'median':>11}{'mean ± std':>24}{'worst':>10}"
        f"{'пастка':>8}{'f≤1e-2':>8}{'ітер→1e-2':>11}{'оцінок':>9}{'час, с':>8}"
    )
    print(hdr)
    print("-" * 126)
    for r in rows:
        ms = f"{r['mean']:.3e} ± {r['std']:.2e}"
        it = "—" if np.isnan(r["iter_to_1e-2"]) else f"{r['iter_to_1e-2']:.0f}"
        print(
            f"{r['config']:<26}{r['best']:>11.3e}{r['median']:>11.3e}{ms:>24}{r['worst']:>10.3f}"
            f"{r['trapped']:>5}/{N_RUNS}{r['succ_1e-2']:>5}/{N_RUNS}{it:>11}{r['evals']:>9}{r['time_s']:>8.2f}"
        )


def main():
    titles = {
        "E1": f"E1. Топологія: gbest vs lbest (кільце). {N_RUNS} прогонів, n=40, 5000 ітерацій, ω=0.7298, c1=c2=1.49618",
        "E2": f"E2. Схема інерції ω(t) для gbest і lbest-кільця (k=4). {N_RUNS} прогонів, c1=c2=1.5",
        "E3": f"E3. Ініціалізація далеко від оптимуму: x_i ∈ [-2.048; -1]. {N_RUNS} прогонів",
    }
    all_rows = []
    for ex, cfgs in EXPERIMENTS.items():
        rows = []
        for name, cfg in cfgs.items():
            runs = [pso(cfg, seed=s) for s in SEEDS]
            rows.append(summarize(name, runs))
            np.savez_compressed(
                os.path.join(
                    OUT,
                    f"{ex}_{name.replace(' ', '_').replace('|', '').replace('>', '').replace('=', '')}.npz",
                ),
                history=np.array([r.history for r in runs]),
                diversity=np.array([r.diversity for r in runs]),
                best_f=np.array([r.best_f for r in runs]),
                best_x=np.array([r.best_x for r in runs]),
                name=name,
            )
        print_table(titles[ex], rows)
        for r in rows:
            r["experiment"] = ex
        all_rows += rows

    with open(
        os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["experiment"] + [k for k in all_rows[0] if k != "experiment"],
        )
        w.writeheader()
        w.writerows(all_rows)


if __name__ == "__main__":
    main()
