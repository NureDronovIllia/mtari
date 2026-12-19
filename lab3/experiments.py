"""
Серії експериментів ЛР №3 (ABC, варіант 2, Розенброк d = 10).
  E0: підбір limit (100 / 400 = SN·d / 1000);
  E1: частка onlooker-бджіл 25 / 50 / 75 %  ×  правило ймовірностей (classic, softmax α=3, α=8);
  E2: ініціалізація далеко від оптимуму x_i ∈ [-2.048; -1].
Запуск: python experiments.py  ->  results/*.npz, results/summary.csv
"""

import csv
import os
from dataclasses import replace

import numpy as np
from abc_alg import ABCConfig, abc
from pso import PSOConfig, pso

N_RUNS = 30
SEEDS = list(range(N_RUNS))
OUT = "results"
os.makedirs(OUT, exist_ok=True)

BASE = ABCConfig(
    dim=10, n_bees=80, onlooker_share=0.5, limit=400, prob="classic", max_evals=200_000
)
PROBS = [
    ("classic", "classic", 0.0),
    ("softmax a=3", "softmax", 3.0),
    ("softmax a=8", "softmax", 8.0),
]
SHARES = [0.25, 0.50, 0.75]

EXPERIMENTS = {
    # E0: підбір limit (класичний ABC, 50 % onlooker)
    "E0": {f"limit={lim}": replace(BASE, limit=lim) for lim in (100, 400, 1000)},
    "E1": {
        f"onl {int(s * 100)}% | {pn}": replace(BASE, onlooker_share=s, prob=p, alpha=a)
        for pn, p, a in PROBS
        for s in SHARES
    },
    "E2": {
        "classic | init far": replace(BASE, init_lb=-2.048, init_ub=-1.0),
        "softmax a=3 | init far": replace(
            BASE, prob="softmax", alpha=3.0, init_lb=-2.048, init_ub=-1.0
        ),
    },
}


def longest_stall(h):
    """Найдовша серія ітерацій без покращення best-so-far."""
    imp = np.r_[True, np.diff(h) < 0]
    idx = np.flatnonzero(imp)
    gaps = np.diff(np.r_[idx, len(h)])
    return int(gaps.max() - 1)


def summarize(name, cfg, runs):
    f = np.array([r.best_f for r in runs])
    e2 = [r.evals_to[1e-1] for r in runs if r.evals_to[1e-1] is not None]
    late = np.array([(r.history[-500] - r.history[-1]) / r.history[-500] for r in runs])
    return {
        "config": name,
        "SN": cfg.SN,
        "onlookers": cfg.n_onlookers,
        "best": f.min(),
        "median": np.median(f),
        "mean": f.mean(),
        "std": f.std(ddof=1),
        "worst": f.max(),
        "over_1": int((f > 1).sum()),
        "succ_0.1": len(e2),
        "evals_to_0.1": np.mean(e2) if e2 else float("nan"),
        "stall_max": np.mean([longest_stall(r.history) for r in runs]),
        "stuck_last500": int(
            (late < 0.01).sum()
        ),  # за останні 500 ітерацій покращення < 1 %
        "iters": int(np.mean([r.n_iter for r in runs])),
        "evals": int(np.mean([r.n_evals for r in runs])),
        "scouts": np.mean([r.n_scouts for r in runs]),
        "time_s": np.mean([r.time_s for r in runs]),
    }


def print_table(title, rows):
    W = 138
    print("\n" + "=" * W)
    print(title)
    print("=" * W)
    print(
        f"{'Конфігурація':<26}{'SN/onl':>7}{'best':>11}{'median':>11}{'mean ± std':>22}{'worst':>8}"
        f"{'f>1':>6}{'f≤0.1':>7}{'оцін→0.1':>10}{'стагн.':>8}{'ітер.':>7}{'оцінок':>8}{'scout':>7}{'час,с':>7}"
    )
    print("-" * W)
    for r in rows:
        ms = f"{r['mean']:.3e} ± {r['std']:.1e}"
        e = "—" if np.isnan(r["evals_to_0.1"]) else f"{r['evals_to_0.1']:.0f}"
        print(
            f"{r['config']:<26}{str(r['SN']) + '/' + str(r['onlookers']):>7}{r['best']:>11.3e}{r['median']:>11.3e}"
            f"{ms:>22}{r['worst']:>8.3f}{r['over_1']:>3}/{N_RUNS}{r['succ_0.1']:>4}/{N_RUNS}{e:>10}{r['stuck_last500']:>5}/{N_RUNS}"
            f"{r['iters']:>7}{r['evals']:>8}{r['scouts']:>7.0f}{r['time_s']:>7.2f}"
        )


def run_pso_comparison():
    """E3: PSO з ЛР №2 за того самого бюджету 200 000 оцінок (40 частинок x 5000 ітерацій)."""
    base = PSOConfig(
        dim=10,
        n_particles=40,
        max_iter=5000,
        inertia="const",
        w=0.7298,
        c1=1.49618,
        c2=1.49618,
    )
    W = 138
    print("\n" + "=" * W)
    print(
        f"E3. Порівняння з PSO з ЛР №2 за того самого бюджету (40 частинок x 5000 ітерацій = 200 040 оцінок). {N_RUNS} прогонів"
    )
    print("=" * W)
    print(
        f"{'Конфігурація':<26}{'best':>18}{'median':>11}{'mean ± std':>22}{'worst':>8}{'f>1':>6}{'f≤0.1':>7}"
    )
    print("-" * W)
    for name, cfg in [
        ("PSO gbest", replace(base, topology="gbest")),
        ("PSO lbest ring k=4", replace(base, topology="ring", ring_k=4)),
    ]:
        runs = [pso(cfg, seed=s) for s in SEEDS]
        f = np.array([r.best_f for r in runs])
        ms = f"{f.mean():.3e} ± {f.std(ddof=1):.1e}"
        print(
            f"{name:<26}{f.min():>18.3e}{np.median(f):>11.3e}{ms:>22}{f.max():>8.3f}"
            f"{int((f > 1).sum()):>3}/{N_RUNS}{int((f <= 0.1).sum()):>4}/{N_RUNS}"
        )
        np.savez_compressed(
            os.path.join(OUT, f"E3_{name.replace(' ', '_').replace('=', '')}.npz"),
            history=np.array([r.history for r in runs]),
            evals=np.tile(40 * (np.arange(5001) + 1), (N_RUNS, 1)),
            best_f=np.array([r.best_f for r in runs]),
            name=name,
        )


def main():
    titles = {
        "E0": f"E0. Підбір limit: класичний ABC, 40 employed + 40 onlooker. {N_RUNS} прогонів, бюджет 200 000 оцінок",
        "E1": f"E1. Частка onlooker-бджіл × правило ймовірностей. {N_RUNS} прогонів, 80 бджіл, limit=400, бюджет 200 000 оцінок",
        "E2": f"E2. Ініціалізація далеко від оптимуму: x_i ∈ [-2.048; -1]. 50 % onlooker, {N_RUNS} прогонів",
    }
    all_rows = []
    for ex, cfgs in EXPERIMENTS.items():
        rows = []
        for name, cfg in cfgs.items():
            runs = [abc(cfg, seed=s) for s in SEEDS]
            rows.append(summarize(name, cfg, runs))
            fn = (
                name.replace(" ", "_")
                .replace("|", "")
                .replace("%", "")
                .replace("=", "")
            )
            L = min(len(r.history) for r in runs)
            np.savez_compressed(
                os.path.join(OUT, f"{ex}_{fn}.npz"),
                history=np.array([r.history[:L] for r in runs]),
                evals=np.array([r.evals_hist[:L] for r in runs]),
                diversity=np.array([r.diversity[:L] for r in runs]),
                best_f=np.array([r.best_f for r in runs]),
                best_x=np.array([r.best_x for r in runs]),
                name=name,
            )
        print_table(titles[ex], rows)
        for r in rows:
            r["experiment"] = ex
        all_rows += rows
    run_pso_comparison()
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
