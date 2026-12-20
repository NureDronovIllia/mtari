"""
Експерименти ЛР №4 (варіант 1: схема А, ε = 0.05, критерій β — «час»).
Запуск: python experiments.py  ->  results/*.csv, вивід таблиць у консоль.
"""
import csv
import json
import os

import numpy as np

from apf import (cross4, scenario, simulate, rule_apf, rule_custom, repulsion_pair,
                 K_ATT, K_REP, R_SENSE, V_MAX, DT, GOAL_TOL, MAX_STEPS)

VARIANT = 1
SCHEME = "А"
EPS = 0.05
BETAS = [0.0, 0.1, 0.5, 1.0, 2.0]
CUSTOM = dict(beta=0.5, r_goal=1.0, d_safe=1.5, k_crowd=0.2)
OUT = "results"
os.makedirs(OUT, exist_ok=True)
FIELDS = ["run", "algorithm", "N", "params", "start_robot1", "start_robot3", "arrived", "collisions",
          "min_dist", "last_step", "reason", "success"]


def row(r, run, note=""):
    return {"run": run, "algorithm": r.algorithm, "N": r.n,
            "params": json.dumps(r.params, ensure_ascii=False) + (f" {note}" if note else ""),
            "start_robot1": f"({r.starts[0][0]:g}; {r.starts[0][1]:g})",
            "start_robot3": f"({r.starts[2][0]:g}; {r.starts[2][1]:g})" if r.n > 2 else "",
            "arrived": f"{r.arrived}/{r.n}", "collisions": r.collisions, "min_dist": round(r.min_dist, 4),
            "last_step": r.last_step, "reason": r.reason, "success": "так" if r.success else "ні"}


def print_rows(title, rows, cols=("run", "N", "algorithm", "start_robot1", "start_robot3", "arrived",
                                  "collisions", "min_dist", "last_step", "reason", "success")):
    widths = {"run": 14, "N": 4, "algorithm": 20, "start_robot1": 14, "start_robot3": 14, "arrived": 8,
              "collisions": 9, "min_dist": 9, "last_step": 7, "reason": 24, "success": 6}
    heads = {"run": "Запуск", "N": "N", "algorithm": "Алгоритм", "start_robot1": "Старт р.1",
             "start_robot3": "Старт р.3", "arrived": "Прибули", "collisions": "Зіткн.", "min_dist": "min d",
             "last_step": "Крок", "reason": "Причина завершення", "success": "Успіх"}
    W = sum(widths[c] for c in cols)
    print("\n" + "=" * W); print(title); print("=" * W)
    print("".join(heads[c].ljust(widths[c]) for c in cols)); print("-" * W)
    for r in rows:
        print("".join(str(r[c]).ljust(widths[c]) for c in cols))


def save_csv(fname, rows):
    with open(os.path.join(OUT, fname), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


def save_positions(fname, r):
    """Позиції всіх роботів на кожному кроці."""
    with open(os.path.join(OUT, fname), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["step"] + [f"{a}{i + 1}" for i in range(r.n) for a in ("x", "y")])
        for t, P in enumerate(r.traj):
            w.writerow([t] + [f"{v:.10f}" for v in P.ravel()])


def self_checks():
    print("=" * 72); print("Самоперевірки"); print("=" * 72)
    s, g = cross4()
    r = simulate(s, g, max_steps=1)
    x1, y1 = r.traj[1][0]
    print(f"1) Перший крок, робот 1: (5, 0) -> ({x1:.10g}, {y1:.10g})   очікується (4.9, 0): "
          f"{'OK' if np.allclose([x1, y1], [4.9, 0.0]) else 'ПОМИЛКА'}")
    B = repulsion_pair(np.array([2.0, 0.0]), np.array([0.0, 0.0]))
    print(f"2) Відштовхування робота в (2, 0) від сусіда в (0, 0): B = ({B[0]:.10g}, {B[1]:.10g}), "
          f"|B| = {np.linalg.norm(B):.10g}, 1/6 = {1 / 6:.10g}: "
          f"{'OK' if np.allclose(B, [1 / 6, 0]) else 'ПОМИЛКА'}")


def part1():
    runs = [("№1", (0, 0)), ("№2", (0, 1e-4)), ("№3", (0, 0.01)),
            ("№4", (0, EPS)),                       # варіант: робот 1 угору на ε
            ("№5", (EPS, 0))]                       # схема А: робот 1 праворуч на ε
    rows, res = [], {}
    for name, e1 in runs:
        s, g = cross4(eps1=e1)
        r = simulate(s, g, rule_apf(0.0), name=name, record_forces=(name == "№1"))
        res[name] = r
        rows.append(row(r, name, f"ε=({e1[0]:g}, {e1[1]:g})"))
    print_rows("Частина І. Базовий APF, N = 4 (цілі незмінні; ε для № 4 і № 5 = 0.05, схема А)", rows)
    save_csv("part1_runs.csv", rows)
    for name in ("№4", "№5"):
        save_positions(f"positions_run{name[1]}.csv", res[name])
    save_positions("positions_run1.csv", res["№1"])

    # сили в запуску №1 на кроці сповільнення
    r1 = res["№1"]
    speed = np.linalg.norm(np.diff(r1.traj, axis=0), axis=2)[:, 0] / DT
    k = int(np.argmax(speed < 0.5))                 # перший крок, коли швидкість робота 1 < 0.5
    A, B, F, V = r1.forces[k]
    P = r1.traj[k]
    print(f"\nСили в запуску №1 на кроці {k + 1} (позиції на початку кроку = після кроку {k}), робот 1:")
    print(f"  p1 = ({P[0][0]:.4f}, {P[0][1]:.4f}), швидкість на попередньому кроці {speed[k - 1]:.3f}, на цьому {speed[k]:.3f}")
    print(f"  A1 = 0.2 (g1 − p1) = ({A[0][0]:.4f}, {A[0][1]:.4f})")
    for j in range(1, 4):
        d = np.linalg.norm(P[0] - P[j]); bij = repulsion_pair(P[0], P[j])
        print(f"  B1{j + 1}: сусід {j + 1} у ({P[j][0]:.4f}, {P[j][1]:.4f}), d = {d:.4f}, B = ({bij[0]:.4f}, {bij[1]:.4f})")
    print(f"  B1 = ({B[0][0]:.4f}, {B[0][1]:.4f});  F1 = A1 + B1 = ({F[0][0]:.4f}, {F[0][1]:.4f}), "
          f"|F1| = {np.linalg.norm(F[0]):.4f};  v1 = ({V[0][0]:.4f}, {V[0][1]:.4f})")
    # фінальний стан блокування
    kf = len(r1.forces) - 1
    A, B, F, V = r1.forces[kf]
    print(f"  На кроці {kf + 1} (блокування): A1 = ({A[0][0]:.4f}, {A[0][1]:.4f}), B1 = ({B[0][0]:.4f}, {B[0][1]:.4f}), "
          f"|F1| = {np.linalg.norm(F[0]):.2e}")
    return res


def part2():
    rows, table = [], {}
    for n in (4, 8, 12):
        for b in BETAS:
            s, g = scenario(n)
            r = simulate(s, g, rule_apf(b), name=f"N{n}-β{b:g}")
            note = "(= запуск №1 частини І)" if (n == 4 and b == 0) else ""
            rows.append(row(r, f"II-{n}-{b:g}", note)); table[(n, b)] = r
    print_rows("Частина ІІ. APF + бічний обхід F = A + B + β·R90(B), ε = 0", rows,
               cols=("run", "N", "algorithm", "arrived", "collisions", "min_dist", "last_step", "reason", "success"))
    save_csv("part2_runs.csv", rows)
    print("\nВибір β за критерієм варіанта (А — «час»: мінімум кроків, за рівності — більша min d):")
    choice = {}
    for n in (4, 8, 12):
        ok = [(table[(n, b)].last_step, -table[(n, b)].min_dist, b) for b in BETAS if table[(n, b)].success]
        if not ok:
            print(f"  N = {n}: успішних запусків немає"); continue
        steps, negd, b = min(ok)
        choice[n] = b
        others = ", ".join(f"β={bb:g}: {st} кр., d={-dd:.4f}" for st, dd, bb in sorted(ok))
        print(f"  N = {n}: β = {b:g} ({steps} кроків, min d = {-negd:.4f}); успішні: {others}")
    return table, choice


def part3():
    rows, res = [], {}
    for n in (14, 16):
        for lab, rule in [("APF+обхід", rule_apf(0.5)), ("власне", rule_custom(**CUSTOM))]:
            s, g = scenario(n)
            r = simulate(s, g, rule, name=f"N{n}-{lab}")
            rows.append(row(r, f"III-{n}-{'β0.5' if lab == 'APF+обхід' else 'own'}")); res[(n, lab)] = r
    print_rows("Частина ІІІ. N = 14 і 16: APF + обхід (β = 0.5) vs власне правило", rows,
               cols=("run", "N", "algorithm", "arrived", "collisions", "min_dist", "last_step", "reason", "success"))
    save_csv("part3_runs.csv", rows)
    # діагностика гіпотези: відстань до цілі в кінці для β = 0.5
    for n in (14, 16):
        r = res[(n, "APF+обхід")]
        dg = np.linalg.norm(r.traj[-1] - r.goals, axis=1)
        spacing = 2 * 5 * np.sin(np.pi / n)
        print(f"  N = {n}, β = 0.5: відстань між сусідніми цілями {spacing:.3f} (< R = 3); "
              f"кінцева відстань до цілі {dg.min():.3f}…{dg.max():.3f} (допуск {GOAL_TOL})")
    # аблація власного правила
    abl = []
    for lab, tag, kw in [("лише послаблення біля цілі (k_crowd = 0)", "fade", dict(CUSTOM, k_crowd=0.0)),
                         ("лише підсилення в натовпі (без послаблення)", "crowd", dict(CUSTOM, r_goal=1e-12))]:
        for n in (14, 16):
            s, g = scenario(n)
            r = simulate(s, g, rule_custom(**kw))
            r.algorithm = "Власне: " + tag
            abl.append(row(r, f"abl-{n}-{tag}", lab))
    print_rows("Аблація власного правила (додатково): fade — лише послаблення біля цілі, crowd — лише підсилення в натовпі", abl,
               cols=("run", "N", "algorithm", "arrived", "collisions", "min_dist", "last_step", "reason", "success"))
    save_csv("part3_ablation.csv", abl)
    s, g = cross4(eps1=(EPS, 0))
    r = simulate(s, g, rule_custom(**CUSTOM))
    print(f"\nВласне правило в умовах запуску №5: прибули {r.arrived}/4, зіткнень {r.collisions}, "
          f"min d = {r.min_dist:.4f}, крок {r.last_step}, {r.reason}")
    return res


def main():
    print(f"Варіант {VARIANT}: схема {SCHEME}, ε = {EPS}. Параметри: K_att={K_ATT}, K_rep={K_REP}, R={R_SENSE}, "
          f"v_max={V_MAX}, dt={DT}, допуск={GOAL_TOL}, ліміт={MAX_STEPS}")
    print(f"Параметри власного правила: {CUSTOM}")
    self_checks()
    part1()
    part2()
    part3()


if __name__ == "__main__":
    main()
