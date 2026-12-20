"""
Лабораторна робота №4. Уникнення зіткнень роботів методом штучних потенціальних полів (APF).
Варіант 1: схема А, ε = 0.05, критерій вибору β — «час».

Модель (за методичними вказівками):
  A_i  = K_ATT (g_i − p_i)                                   притягування до цілі
  B_ij = K_REP (1/d_ij − 1/R) (p_i − p_j) / d_ij^3,  d_ij ≤ R  відштовхування від сусіда
  F_i  = A_i + B_i + β R90(B_i)                              (β = 0 — базовий APF)
  v_i  = F_i / max(1, |F_i|),   p_i ← p_i + DT · v_i          синхронне оновлення
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ------------------------------------------------------------------ параметри моделі
ROBOT_RADIUS = 0.5      # радіус диска робота
COLLISION_DIST = 1.0    # 2 · радіус: відстань між центрами < 1 — зіткнення
K_ATT = 0.2             # коефіцієнт притягування
K_REP = 4.0             # коефіцієнт відштовхування
R_SENSE = 3.0           # радіус взаємодії (бачення сусідів)
V_MAX = 1.0             # гранична швидкість
DT = 0.1                # крок часу
GOAL_TOL = 0.1          # допуск прибуття до цілі
MAX_STEPS = 500         # ліміт кроків
DEADLOCK_WINDOW = 20    # останні кроки для перевірки блокування
DEADLOCK_EPS = 1e-6     # поріг зміщення для блокування


# ------------------------------------------------------------------ сценарії
def cross4(eps1=(0.0, 0.0), eps3=(0.0, 0.0)):
    """Чотири роботи з таблиці с. 1; eps1/eps3 — зміщення стартів роботів 1 і 3 (dx, dy)."""
    starts = np.array([[5.0, 0.0], [0.0, 5.0], [-5.0, 0.0], [0.0, -5.0]])
    goals = np.array([[-5.0, 0.0], [0.0, -5.0], [5.0, 0.0], [0.0, 5.0]])   # цілі незмінні
    starts[0] += eps1
    starts[2] += eps3
    return starts, goals


def circle(n: int, radius: float = 5.0):
    """N роботів рівномірно на колі радіуса 5; перший у (5, 0); ціль — протилежна точка."""
    ang = 2 * np.pi * np.arange(n) / n
    starts = np.c_[radius * np.cos(ang), radius * np.sin(ang)]
    starts[np.abs(starts) < 1e-12] = 0.0
    return starts, -starts


def scenario(n: int):
    return cross4() if n == 4 else circle(n)


# ------------------------------------------------------------------ сили
def attraction(p, g):
    return K_ATT * (g - p)


def repulsion_pair(pi, pj):
    """Сила відштовхування робота i від сусіда j (0, якщо d > R)."""
    diff = pi - pj
    d = np.linalg.norm(diff)
    if d == 0 or d > R_SENSE:
        return np.zeros(2)
    return K_REP * (1.0 / d - 1.0 / R_SENSE) * diff / d ** 3


def rot90(v):
    """Поворот на 90° проти годинникової стрілки: (x, y) -> (−y, x)."""
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def limit_speed(F):
    norm = np.linalg.norm(F, axis=-1, keepdims=True)
    return F / np.maximum(1.0, norm)


# ------------------------------------------------------------------ правила керування
def rule_apf(beta: float = 0.0):
    """Базовий APF (beta = 0) або APF з бічним обходом (частина ІІ)."""
    def rule(i, P, G, nb, Bi, Ai):
        return Ai + Bi + beta * rot90(Bi)
    rule.label = "APF" if beta == 0 else f"APF+обхід β={beta:g}"
    rule.params = {"beta": beta}
    return rule


# ------------------------------------------------------------------ симуляція
@dataclass
class RunResult:
    name: str
    algorithm: str
    n: int
    params: dict
    arrived: int
    collisions: int
    min_dist: float
    last_step: int
    reason: str
    success: bool
    traj: np.ndarray                    # (steps+1, N, 2)
    starts: np.ndarray
    goals: np.ndarray
    arrive_step: np.ndarray             # крок прибуття кожного робота (−1 — не прибув)
    forces: list = field(default_factory=list)   # (A, B, F, v) по кроках, якщо record_forces


def simulate(starts, goals, rule=None, name="", max_steps=MAX_STEPS, record_forces=False) -> RunResult:
    rule = rule or rule_apf(0.0)
    P = np.array(starts, dtype=float)
    G = np.array(goals, dtype=float)
    n = len(P)
    arrived = np.zeros(n, dtype=bool)
    arrive_step = -np.ones(n, dtype=int)
    traj = [P.copy()]
    forces = []

    iu, ju = np.triu_indices(n, 1)
    overlapping = np.zeros(len(iu), dtype=bool)
    collisions = 0

    def pair_dists(P):
        return np.linalg.norm(P[iu] - P[ju], axis=1)

    d0 = pair_dists(P)
    min_dist = d0.min()
    overlapping = d0 < COLLISION_DIST
    collisions += int(overlapping.sum())
    reason, step = None, 0

    for step in range(1, max_steps + 1):
        P0 = P.copy()                                  # позиції на початку кроку
        diff = P0[:, None, :] - P0[None, :, :]         # p_i − p_j
        D = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(D, np.inf)
        if (D == 0).any():                             # центри збіглися
            reason = "Збіг центрів"
            step -= 1
            break
        V = np.zeros_like(P0)
        A_all = attraction(P0, G)
        mask = D <= R_SENSE
        coef = np.where(mask, K_REP * (1.0 / D - 1.0 / R_SENSE) / D ** 3, 0.0)
        B_all = (coef[:, :, None] * diff).sum(axis=1)
        F_all = np.zeros_like(P0)
        for i in range(n):
            if arrived[i]:
                continue
            nb = np.flatnonzero(mask[i])
            F_all[i] = rule(i, P0, G, nb, B_all[i], A_all[i])
        V[~arrived] = limit_speed(F_all[~arrived])
        if record_forces:
            forces.append((A_all.copy(), B_all.copy(), F_all.copy(), V.copy()))
        P = P0 + DT * V                                # синхронне оновлення
        traj.append(P.copy())

        # прибуття
        newly = (~arrived) & (np.linalg.norm(P - G, axis=1) <= GOAL_TOL)
        arrived |= newly
        arrive_step[newly] = step

        # зіткнення: нова подія — перехід пари в стан перекриття
        d = pair_dists(P)
        min_dist = min(min_dist, d.min())
        now = d < COLLISION_DIST
        collisions += int((now & ~overlapping).sum())
        overlapping = now
        if (d == 0).any():
            reason = "Збіг центрів"
            break
        if arrived.all():
            reason = "Усі прибули"
            break

    traj = np.array(traj)
    if reason is None:
        moves = np.linalg.norm(np.diff(traj[-(DEADLOCK_WINDOW + 1):], axis=0), axis=2)
        reason = "Блокування" if (moves < DEADLOCK_EPS).all() else "Вичерпано ліміт кроків"
    success = bool(arrived.all() and collisions == 0)
    return RunResult(name=name, algorithm=getattr(rule, "label", "rule"), n=n,
                     params=getattr(rule, "params", {}), arrived=int(arrived.sum()),
                     collisions=collisions, min_dist=float(min_dist), last_step=len(traj) - 1,
                     reason=reason, success=success, traj=traj, starts=np.array(starts),
                     goals=G, arrive_step=arrive_step, forces=forces)


def rule_custom(beta: float = 0.5, r_goal: float = 1.0, d_safe: float = 1.5, k_crowd: float = 0.0, n0: int = 2):
    """Власне правило (частина ІІІ): «послаблення біля цілі + підсилення в натовпі».
    1) Біля власної цілі (‖g_i − p_i‖ < r_goal) відштовхування від сусідів, далших за d_safe,
       множиться на ‖g_i − p_i‖ / r_goal (згасає до 0 на цілі); від близьких сусідів (d ≤ d_safe)
       робот відштовхується повністю — безпека зберігається.
    2) Коефіцієнт відштовхування зростає з кількістю сусідів у радіусі 3:
       K_i = K_REP · (1 + k_crowd · max(0, m_i − n0)).
    3) Бічний обхід, як у частині ІІ: F = A + B + β R90(B)."""
    def rule(i, P, G, nb, Bi, Ai):
        nb = nb[nb != i]
        dg = np.linalg.norm(G[i] - P[i])
        fade = min(1.0, dg / r_goal)
        crowd = 1.0 + k_crowd * max(0, len(nb) - n0)
        B = np.zeros(2)
        for j in nb:
            d = np.linalg.norm(P[i] - P[j])
            w = 1.0 if d <= d_safe else fade
            B += w * crowd * repulsion_pair(P[i], P[j])
        return Ai + B + beta * rot90(B)
    rule.label = "Власне правило"
    rule.params = {"beta": beta, "r_goal": r_goal, "d_safe": d_safe, "k_crowd": k_crowd, "n0": n0}
    return rule
