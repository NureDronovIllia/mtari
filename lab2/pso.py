"""
Лабораторна робота №2. Particle Swarm Optimization (PSO).
Варіант 2: долина Розенброка, d = 10, x_i ∈ [-2.048, 2.048].

Реалізовано:
  * gbest-PSO (повна топологія: кожна частинка бачить найкращу точку рою);
  * lbest-PSO (кільцева топологія з k сусідами, напр. k = 4: по 2 з кожного боку);
  * схеми інерції: константа, лінійне спадання ω(t), випадкова ω;
  * обмеження швидкості v_max;
  * обробка меж: відсікання (clamping) з обнуленням швидкості;
  * критерії зупинки: max_iter та/або поріг значення цільової функції.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# Цільова функція
# --------------------------------------------------------------------------
def rosenbrock(X: np.ndarray) -> np.ndarray:
    """Функція Розенброка. X: (n, d) -> (n,). Векторизовано по частинках."""
    X = np.atleast_2d(X)
    return np.sum(
        100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1
    )


# --------------------------------------------------------------------------
# Налаштування та результат
# --------------------------------------------------------------------------
@dataclass
class PSOConfig:
    dim: int = 10
    lb: float = -2.048
    ub: float = 2.048
    n_particles: int = 40
    max_iter: int = 2000
    topology: str = "gbest"  # "gbest" або "ring"
    ring_k: int = 4  # кількість сусідів у кільці (парне число)
    inertia: str = "linear"  # "const", "linear", "random"
    w: float = 0.7  # для inertia="const"
    w_max: float = 0.9  # для inertia="linear"
    w_min: float = 0.4
    c1: float = 1.5  # когнітивний коефіцієнт
    c2: float = 1.5  # соціальний коефіцієнт
    vmax_frac: float = 0.2  # v_max = vmax_frac * (ub - lb)
    target: float | None = None  # поріг f для дострокової зупинки
    init_lb: float | None = None  # область ініціалізації (None -> [lb, ub])
    init_ub: float | None = None


@dataclass
class PSOResult:
    best_x: np.ndarray
    best_f: float
    history: np.ndarray  # best-so-far по ітераціях (глобально по рою)
    diversity: np.ndarray  # середня відстань частинок до центру рою
    n_iter: int
    n_evals: int
    time_s: float
    iters_to: dict = field(default_factory=dict)  # ітерація досягнення порогів


def ring_neighbors(n: int, k: int) -> np.ndarray:
    """Індекси сусідів у кільці: сама частинка + k/2 зліва + k/2 справа."""
    h = k // 2
    offsets = np.arange(-h, h + 1)
    return (np.arange(n)[:, None] + offsets[None, :]) % n  # (n, k+1)


# --------------------------------------------------------------------------
# Основний алгоритм
# --------------------------------------------------------------------------
def pso(
    cfg: PSOConfig,
    seed: int,
    func=rosenbrock,
    record_positions: bool = False,
    thresholds=(1e-2, 1e-4, 1e-6),
):
    rng = np.random.default_rng(seed)
    n, d = cfg.n_particles, cfg.dim
    lb, ub = cfg.lb, cfg.ub
    vmax = cfg.vmax_frac * (ub - lb)

    t0 = time.perf_counter()

    # Ініціалізація: позиції рівномірно в області, швидкості в [-vmax, vmax]
    ilb = lb if cfg.init_lb is None else cfg.init_lb
    iub = ub if cfg.init_ub is None else cfg.init_ub
    X = rng.uniform(ilb, iub, size=(n, d))
    V = rng.uniform(-vmax, vmax, size=(n, d))
    F = func(X)
    n_evals = n

    P = X.copy()  # особисті найкращі позиції (pbest)
    Pf = F.copy()  # значення f у pbest

    neigh = ring_neighbors(n, cfg.ring_k) if cfg.topology == "ring" else None

    g_idx = int(np.argmin(Pf))
    gbest_x, gbest_f = P[g_idx].copy(), float(Pf[g_idx])

    history = np.empty(cfg.max_iter + 1)
    history[0] = gbest_f
    diversity = np.empty(cfg.max_iter + 1)
    diversity[0] = np.linalg.norm(X - X.mean(0), axis=1).mean()
    iters_to = {thr: None for thr in thresholds}
    positions = [X.copy()] if record_positions else None

    it = 0
    for it in range(1, cfg.max_iter + 1):
        # --- коефіцієнт інерції ω(t)
        if cfg.inertia == "const":
            w = cfg.w
        elif cfg.inertia == "linear":
            w = cfg.w_max - (cfg.w_max - cfg.w_min) * (it - 1) / (cfg.max_iter - 1)
        elif cfg.inertia == "random":
            w = rng.uniform(0.4, 0.9)
        else:
            raise ValueError(cfg.inertia)

        # --- «соціальний» лідер для кожної частинки
        if cfg.topology == "gbest":
            L = np.broadcast_to(gbest_x, (n, d))
        else:  # lbest: найкраща pbest серед сусідів у кільці
            best_in_nb = neigh[np.arange(n), np.argmin(Pf[neigh], axis=1)]
            L = P[best_in_nb]

        # --- оновлення швидкості та позиції
        r1 = rng.random((n, d))
        r2 = rng.random((n, d))
        V = w * V + cfg.c1 * r1 * (P - X) + cfg.c2 * r2 * (L - X)
        np.clip(V, -vmax, vmax, out=V)  # обмеження швидкості
        X = X + V

        # --- обробка меж: відсікання + обнулення швидкості по порушених координатах
        out = (X < lb) | (X > ub)
        if out.any():
            np.clip(X, lb, ub, out=X)
            V[out] = 0.0

        # --- оцінка та оновлення pbest / gbest
        F = func(X)
        n_evals += n
        improved = F < Pf
        P[improved] = X[improved]
        Pf[improved] = F[improved]
        g_idx = int(np.argmin(Pf))
        if Pf[g_idx] < gbest_f:
            gbest_f = float(Pf[g_idx])
            gbest_x = P[g_idx].copy()

        history[it] = gbest_f
        diversity[it] = np.linalg.norm(X - X.mean(0), axis=1).mean()
        for thr in thresholds:
            if iters_to[thr] is None and gbest_f <= thr:
                iters_to[thr] = it
        if record_positions:
            positions.append(X.copy())

        if cfg.target is not None and gbest_f <= cfg.target:
            break

    elapsed = time.perf_counter() - t0
    res = PSOResult(
        best_x=gbest_x,
        best_f=gbest_f,
        history=history[: it + 1],
        diversity=diversity[: it + 1],
        n_iter=it,
        n_evals=n_evals,
        time_s=elapsed,
        iters_to=iters_to,
    )
    if record_positions:
        return res, np.array(positions)
    return res
