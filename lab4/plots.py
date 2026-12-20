"""
Графіки ЛР №4: траєкторії (однаковий масштаб, старти, цілі, напрямки руху, підписи),
підсумки частини ІІ, динаміка відстаней у частині ІІІ.
Запуск: python plots.py  ->  outputs/*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from apf import cross4, scenario, simulate, rule_apf, rule_custom, ROBOT_RADIUS, GOAL_TOL
from experiments import EPS, BETAS, CUSTOM

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11})
LIM = 6.6


def draw_traj(ax, r, title, arrow_every=25, show_disks=True):
    n = r.n
    cmap = plt.get_cmap("tab10" if n <= 10 else "tab20")
    for i in range(n):
        c = cmap(i % cmap.N)
        xy = r.traj[:, i]
        ax.plot(xy[:, 0], xy[:, 1], "-", color=c, lw=1.6)
        # стрілки напрямку руху
        for t in range(arrow_every, len(xy) - 1, arrow_every):
            d = xy[t + 1] - xy[t]
            if np.linalg.norm(d) > 1e-4:
                ax.annotate("", xy=xy[t] + d / np.linalg.norm(d) * 0.35, xytext=xy[t],
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, mutation_scale=11))
        ax.plot(*r.starts[i], "o", mfc="none", mec=c, ms=15, mew=2.4, zorder=5,
                label=f"робот {i + 1}" if n <= 8 else None)
        ax.plot(*r.goals[i], "X", color=c, ms=8, mec="k", mew=0.6, zorder=6)
        if show_disks:
            ax.add_patch(Circle(xy[-1], ROBOT_RADIUS, fill=False, ec=c, lw=1.0, ls="--", zorder=4))
        if n <= 8:
            ax.annotate(str(i + 1), r.starts[i], textcoords="offset points", xytext=(8, 8), fontsize=10, fontweight="bold", color=c)
    if n <= 8:
        ax.legend(loc="lower left", fontsize=8, ncol=2 if n > 4 else 1, title="○ старт, ✖ ціль", title_fontsize=8)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
    ax.grid(alpha=0.3); ax.set_xlabel("x"); ax.set_ylabel("y")
    status = (f"прибули {r.arrived}/{n}, зіткнень {r.collisions}, min d = {r.min_dist:.3f},\n"
              f"крок {r.last_step}, {r.reason}")
    ax.set_title(f"{title}\n{status}", fontsize=10)


def legend_note(fig):
    fig.text(0.5, 0.008, "○ — старт,  ✖ — ціль (того самого кольору),  стрілки — напрямок руху,\nпунктирне коло — робот (r = 0.5) у кінці запуску",
             ha="center", va="bottom", fontsize=9)


def single(r, title, fname):
    fig, ax = plt.subplots(figsize=(7, 7.7))
    draw_traj(ax, r, title)
    legend_note(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)


def pair(r1, t1, r2, t2, fname, suptitle=None):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.8))
    draw_traj(axes[0], r1, t1); draw_traj(axes[1], r2, t2)
    if suptitle: fig.suptitle(suptitle, fontsize=13, y=0.995)
    legend_note(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(os.path.join(OUT, fname), dpi=140); plt.close(fig)


def part2_summary(fname="05_part2_beta.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for n, mk in [(4, "o"), (8, "s"), (12, "^")]:
        steps, dmin = [], []
        for b in BETAS:
            s, g = scenario(n); r = simulate(s, g, rule_apf(b))
            steps.append(r.last_step if r.success else np.nan); dmin.append(r.min_dist)
        x = np.arange(len(BETAS))
        axes[0].plot(x, steps, mk + "-", label=f"N = {n}")
        axes[1].plot(x, dmin, mk + "-", label=f"N = {n}")
    for ax in axes:
        ax.set_xticks(np.arange(len(BETAS))); ax.set_xticklabels([f"{b:g}" for b in BETAS])
        ax.set_xlabel("β"); ax.grid(alpha=0.3); ax.legend()
    axes[0].set_ylabel("Кроків до прибуття всіх (лише успішні)")
    axes[0].set_title("Час: кількість кроків (пропуск — невдалий запуск)")
    axes[1].axhline(1.0, color="r", ls="--", lw=1); axes[1].text(0.05, 1.005, "межа зіткнення d = 1", color="r", fontsize=9)
    axes[1].set_ylabel("Мінімальна відстань між центрами"); axes[1].set_title("Мінімальна відстань за весь запуск")
    fig.suptitle("Частина ІІ. APF + бічний обхід: вплив β (ε = 0)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)


def part3_dynamics(fname="08_part3_dynamics.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for n, ls in [(14, "-"), (16, "--")]:
        for lab, rule, c in [("APF+обхід β=0.5", rule_apf(0.5), "tab:red"), ("власне правило", rule_custom(**CUSTOM), "tab:green")]:
            s, g = scenario(n); r = simulate(s, g, rule)
            T = r.traj
            dg = np.linalg.norm(T - r.goals[None], axis=2).max(axis=1)
            iu, ju = np.triu_indices(n, 1)
            dm = np.linalg.norm(T[:, iu] - T[:, ju], axis=2).min(axis=1)
            axes[0].plot(dg, ls, color=c, label=f"N={n}, {lab}")
            axes[1].plot(dm, ls, color=c, label=f"N={n}, {lab}")
    axes[0].axhline(GOAL_TOL, color="k", ls=":", lw=1); axes[0].text(300, GOAL_TOL * 1.15, "допуск 0.1", fontsize=9)
    axes[0].set_yscale("log"); axes[0].set_ylim(0.05, 15)
    axes[0].set_xlabel("Крок"); axes[0].set_ylabel("Найбільша відстань робота до цілі")
    axes[0].set_title("Відстань до цілі найвіддаленішого робота")
    axes[1].axhline(1.0, color="k", ls=":", lw=1); axes[1].text(300, 1.01, "межа зіткнення d = 1", fontsize=9)
    axes[1].set_ylim(0.9, 2.6); axes[1].set_xlabel("Крок"); axes[1].set_ylabel("Мінімальна відстань між центрами")
    axes[1].set_title("Найменша відстань між роботами на кроці")
    for ax in axes: ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Частина ІІІ. Перевірка гіпотези: прибуття та безпечна відстань")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)


def make_all():
    runs = {}
    for name, e1 in [("№1", (0, 0)), ("№4", (0, EPS)), ("№5", (EPS, 0))]:
        s, g = cross4(eps1=e1); runs[name] = simulate(s, g, rule_apf(0.0))
    single(runs["№4"], f"Запуск №4: APF, N = 4, робот 1 стартує в (5; {EPS}) — зміщення вгору на ε = {EPS}", "01_run4.png")
    single(runs["№5"], f"Запуск №5 (схема А): APF, N = 4, робот 1 стартує в ({5 + EPS:g}; 0) — зміщення праворуч на ε", "02_run5.png")
    single(runs["№1"], "Запуск №1: APF, N = 4, ε = 0 (симетричний старт)", "03_run1.png")
    s, g = scenario(12); r12 = simulate(s, g, rule_apf(1.0))
    s, g = scenario(8); r8 = simulate(s, g, rule_apf(2.0))
    pair(r8, "N = 8, APF + бічний обхід, β = 2 (обрано за критерієм А)",
         r12, "N = 12, APF + бічний обхід, β = 1 (обрано за критерієм А)", "04_part2_traj.png",
         "Частина ІІ. Траєкторії за ненульового β, ε = 0")
    part2_summary()
    for n, fn in [(14, "06_part3_n14.png"), (16, "07_part3_n16.png")]:
        s, g = scenario(n)
        a = simulate(s, g, rule_apf(0.5)); b = simulate(s, g, rule_custom(**CUSTOM))
        pair(a, f"N = {n}, APF + бічний обхід, β = 0.5",
             b, f"N = {n}, власне правило (β = 0.5, r_goal = 1, d_safe = 1.5, k_crowd = 0.2)",
             fn, f"Частина ІІІ. N = {n}: однакові старти й цілі")
    part3_dynamics()


if __name__ == "__main__":
    make_all()
