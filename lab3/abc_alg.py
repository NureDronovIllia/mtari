"""
Лабораторна робота №3. Алгоритм штучної бджолиної колонії (Artificial Bee Colony, ABC).
Варіант 2: долина Розенброка, d = 10, x_i ∈ [-2.048, 2.048] (як у ЛР №2).

Реалізовано:
  * класичний неперервний ABC (employed / onlooker / scout фази);
  * довільна частка onlooker-бджіл у колонії фіксованого розміру;
  * два правила ймовірностей вибору джерел onlooker-бджолами:
      - "classic":  p_i = fit_i / Σ fit_j,  fit = 1 / (1 + f);
      - "softmax":  p_i = exp(-α·f̃_i) / Σ exp(-α·f̃_j),  f̃_i = (f_i − f_min) / (f_med − f_min);
  * критерії зупинки: бюджет оцінок цільової функції, поріг f, відсутність покращення.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


def rosenbrock(X: np.ndarray) -> np.ndarray:
    """Функція Розенброка. X: (n, d) -> (n,)."""
    X = np.atleast_2d(X)
    return np.sum(
        100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1
    )


@dataclass
class ABCConfig:
    dim: int = 10
    lb: float = -2.048
    ub: float = 2.048
    n_bees: int = 80  # загальна кількість робочих бджіл (employed + onlooker)
    onlooker_share: float = 0.5  # частка onlooker-бджіл
    limit: int = 400  # ліміт невдалих спроб (SN·d) до перетворення на scout
    prob: str = "classic"  # "classic" або "softmax"
    alpha: float = 5.0  # параметр softmax
    max_evals: int = 200_000  # бюджет оцінок цільової функції
    target: float | None = None  # поріг f для дострокової зупинки
    stall_iters: int | None = None  # зупинка при відсутності покращення N ітерацій
    init_lb: float | None = None  # область ініціалізації (None -> [lb, ub])
    init_ub: float | None = None

    @property
    def n_onlookers(self) -> int:
        return int(round(self.n_bees * self.onlooker_share))

    @property
    def SN(self) -> int:  # кількість джерел = кількість employed-бджіл
        return self.n_bees - self.n_onlookers


@dataclass
class ABCResult:
    best_x: np.ndarray
    best_f: float
    history: np.ndarray  # best-so-far після кожної ітерації (циклу з трьох фаз)
    evals_hist: np.ndarray  # кумулятивна кількість оцінок після кожної ітерації
    diversity: np.ndarray  # середня відстань джерел до їхнього центру
    n_iter: int
    n_evals: int
    n_scouts: int
    time_s: float
    stop_reason: str
    evals_to: dict = field(default_factory=dict)


def probabilities(F: np.ndarray, cfg: ABCConfig) -> np.ndarray:
    """Ймовірності вибору джерел onlooker-бджолами."""
    if cfg.prob == "classic":
        fit = 1.0 / (1.0 + F)  # f >= 0 для Розенброка
        return fit / fit.sum()
    if cfg.prob == "softmax":
        # нормування на медіану: найкраще джерело -> 0, медіанне -> 1,
        # тобто медіанне джерело отримує вагу e^(-α) відносно найкращого
        scale = np.median(F) - F.min()
        Fn = (F - F.min()) / scale if scale > 0 else np.zeros_like(F)
        e = np.exp(-cfg.alpha * Fn)
        return e / e.sum()
    raise ValueError(cfg.prob)


def abc(
    cfg: ABCConfig,
    seed: int,
    func=rosenbrock,
    record_sources: bool = False,
    thresholds=(1e-1, 1e-2, 1e-3),
):
    rng = np.random.default_rng(seed)
    SN, n_onl, d = cfg.SN, cfg.n_onlookers, cfg.dim
    lb, ub = cfg.lb, cfg.ub
    t0 = time.perf_counter()

    ilb = lb if cfg.init_lb is None else cfg.init_lb
    iub = ub if cfg.init_ub is None else cfg.init_ub
    X = rng.uniform(ilb, iub, size=(SN, d))  # джерела нектару
    F = func(X)
    trial = np.zeros(SN, dtype=int)
    n_evals = SN

    b = int(np.argmin(F))
    best_x, best_f = X[b].copy(), float(F[b])
    history, evals_hist = [best_f], [n_evals]
    diversity = [np.linalg.norm(X - X.mean(0), axis=1).mean()]
    evals_to = {thr: None for thr in thresholds}
    snapshots = [(X.copy(), best_x.copy())] if record_sources else None
    n_scouts, stall, it = 0, 0, 0
    stop_reason = "max_evals"

    def try_moves(idx):
        """Пошук біля джерел idx: v_ij = x_ij + φ(x_ij − x_kj), жадібний відбір."""
        nonlocal n_evals
        m = len(idx)
        k = rng.integers(0, SN - 1, size=m)
        k = k + (k >= idx)  # k ≠ i
        j = rng.integers(0, d, size=m)  # змінюється одна координата
        phi = rng.uniform(-1.0, 1.0, size=m)
        V = X[idx].copy()
        V[np.arange(m), j] = X[idx, j] + phi * (X[idx, j] - X[k, j])
        np.clip(V, lb, ub, out=V)
        FV = func(V)
        n_evals += m
        # якщо одне джерело обрали кілька onlooker-бджіл — лишаємо найкращого кандидата
        order = np.lexsort((FV, idx))
        idx_s, first = idx[order], np.ones(m, dtype=bool)
        first[1:] = idx_s[1:] != idx_s[:-1]
        sel = order[first]
        better = FV[sel] < F[idx[sel]]
        src = idx[sel]
        X[src[better]] = V[sel][better]
        F[src[better]] = FV[sel][better]
        trial[src[better]] = 0
        trial[src[~better]] += 1
        # для повторно обраних джерел кожна невдала бджола також збільшує trial
        dup = np.ones(m, dtype=bool)
        dup[sel] = False
        if dup.any():
            np.add.at(trial, idx[dup], (FV[dup] >= F[idx[dup]]).astype(int))

    while n_evals < cfg.max_evals:
        it += 1
        # 1) employed bees: кожна бджола досліджує окіл свого джерела
        try_moves(np.arange(SN))
        # 2) onlooker bees: вибір джерел за ймовірностями
        if n_onl > 0:
            p = probabilities(F, cfg)
            try_moves(rng.choice(SN, size=n_onl, p=p))
        # 3) scout: джерело з найбільшим trial > limit покидається
        w = int(np.argmax(trial))
        if trial[w] > cfg.limit:
            # запам'ятовуємо найкраще перед покиданням
            if F[w] < best_f:
                best_f, best_x = float(F[w]), X[w].copy()
            X[w] = rng.uniform(lb, ub, size=d)
            F[w] = func(X[w : w + 1])[0]
            trial[w] = 0
            n_evals += 1
            n_scouts += 1

        b = int(np.argmin(F))
        if F[b] < best_f:
            best_f, best_x = float(F[b]), X[b].copy()
            stall = 0
        else:
            stall += 1
        history.append(best_f)
        evals_hist.append(n_evals)
        diversity.append(np.linalg.norm(X - X.mean(0), axis=1).mean())
        for thr in thresholds:
            if evals_to[thr] is None and best_f <= thr:
                evals_to[thr] = n_evals
        if record_sources:
            snapshots.append((X.copy(), best_x.copy()))

        if cfg.target is not None and best_f <= cfg.target:
            stop_reason = "target"
            break
        if cfg.stall_iters is not None and stall >= cfg.stall_iters:
            stop_reason = "stall"
            break

    res = ABCResult(
        best_x=best_x,
        best_f=best_f,
        history=np.array(history),
        evals_hist=np.array(evals_hist),
        diversity=np.array(diversity),
        n_iter=it,
        n_evals=n_evals,
        n_scouts=n_scouts,
        time_s=time.perf_counter() - t0,
        stop_reason=stop_reason,
        evals_to=evals_to,
    )
    if record_sources:
        return res, snapshots
    return res
