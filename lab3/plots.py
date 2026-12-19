"""
Графіки та візуалізація для ЛР №3 (ABC, Розенброк).
Запуск: python plots.py  (після experiments.py)  ->  outputs/*.png
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from abc_alg import ABCConfig, abc, probabilities, rosenbrock
from matplotlib.colors import LogNorm

OUT, RES = "outputs", "results"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
LB, UB = -2.048, 2.048


def load(prefix):
    return {
        str(np.load(p)["name"]): np.load(p)
        for p in sorted(glob.glob(os.path.join(RES, f"{prefix}_*.npz")))
    }


def band(ax, z, label, x=None, color=None):
    h = z["history"]
    x = np.arange(h.shape[1]) if x is None else x
    med = np.median(h, axis=0)
    q1, q3 = np.percentile(h, [25, 75], axis=0)
    (line,) = ax.plot(x, med, lw=2, label=label, color=color)
    ax.fill_between(x, q1, q3, color=line.get_color(), alpha=0.15)


def conv(data, keys, title, fname, labels=None):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, k in enumerate(keys):
        band(ax, data[k], labels[i] if labels else k)
    ax.set_yscale("log")
    ax.set_xlabel("Ітерація (цикл employed → onlooker → scout)")
    ax.set_ylabel("best-so-far f(x)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def conv_prob_by_share(e1, fname="03_convergence_prob_by_share.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, s in zip(axes, (25, 50, 75)):
        for pn, lab in [
            ("classic", "classic"),
            ("softmax a=3", "softmax α=3"),
            ("softmax a=8", "softmax α=8"),
        ]:
            band(ax, e1[f"onl {s}% | {pn}"], lab)
        ax.set_yscale("log")
        ax.set_title(f"{s} % onlooker-бджіл")
        ax.set_xlabel("Ітерація")
    axes[0].set_ylabel("best-so-far f(x)")
    axes[0].legend()
    fig.suptitle(
        "E1. Класична формула ймовірностей vs softmax (медіана та квартилі за 30 прогонами)"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=140)
    plt.close(fig)


def boxplot_grid(e1, fname="04_boxplot_E1.png"):
    keys = [
        f"onl {s}% | {p}"
        for p in ("classic", "softmax a=3", "softmax a=8")
        for s in (25, 50, 75)
    ]
    labels = [
        k.replace("onl ", "").replace(" | ", "\n").replace("a=", "α=") for k in keys
    ]
    fig, ax = plt.subplots(figsize=(12, 5))
    vals = [e1[k]["best_f"] for k in keys]
    ax.boxplot(vals, tick_labels=labels)
    colors = ["tab:blue"] * 3 + ["tab:orange"] * 3 + ["tab:green"] * 3
    for i, (v, c) in enumerate(zip(vals, colors), 1):
        ax.scatter(
            np.random.default_rng(i).normal(i, 0.05, len(v)),
            v,
            s=12,
            alpha=0.6,
            color=c,
        )
    ax.set_yscale("log")
    ax.set_ylabel("Кінцеве f(x), 30 прогонів")
    ax.set_title(
        "E1. Розподіл кінцевих значень f: частка onlooker × правило ймовірностей"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def diversity_plot(e1, fname="05_diversity.png"):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, lab in [
        ("onl 25% | classic", "25 %, classic"),
        ("onl 50% | classic", "50 %, classic"),
        ("onl 75% | classic", "75 %, classic"),
        ("onl 25% | softmax a=3", "25 %, softmax α=3"),
        ("onl 75% | softmax a=3", "75 %, softmax α=3"),
    ]:
        ax.plot(
            np.median(e1[k]["diversity"], axis=0),
            lw=2,
            label=lab,
            ls="--" if "softmax" in k else "-",
        )
    ax.set_xlabel("Ітерація")
    ax.set_ylabel("Середня відстань джерел до центру")
    ax.set_title("Різноманіття джерел (медіана за 30 прогонами)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def prob_illustration(fname="06_probabilities.png", it=1000):
    """Ймовірності вибору джерел для одного й того самого набору джерел (класичний ABC, ітерація it)."""
    cfg = ABCConfig(onlooker_share=0.5, prob="classic")
    _, snaps = abc(cfg, seed=42, record_sources=True)
    F = np.sort(rosenbrock(snaps[it][0]))
    r = np.arange(1, len(F) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(r, F, "o-", color="gray", ms=4)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Ранг джерела (1 — найкраще)")
    axes[0].set_ylabel("f(x)")
    axes[0].set_title(f"Значення f 40 джерел на {it}-й ітерації")
    for p, a, lab, c in [
        ("classic", 0, "classic: p = fit / Σfit", "tab:blue"),
        ("softmax", 3, "softmax α=3", "tab:orange"),
        ("softmax", 8, "softmax α=8", "tab:green"),
    ]:
        pr = probabilities(F, ABCConfig(prob=p, alpha=a))
        axes[1].plot(
            r, pr, "o-", ms=4, label=f"{lab}  (топ-5: {pr[:5].sum():.0%})", color=c
        )
    axes[1].axhline(1 / len(F), color="k", ls=":", lw=1, label="рівномірний вибір 1/SN")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-5, 1)
    axes[1].set_xlabel("Ранг джерела (1 — найкраще)")
    axes[1].set_ylabel("Ймовірність вибору p_i")
    axes[1].set_title("Ймовірності вибору p_i для того самого набору джерел")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=140)
    plt.close(fig)


def pso_comparison(e1, e3, fname="08_abc_vs_pso.png"):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for z, lab in [
        (e1["onl 50% | classic"], "ABC classic, 50 % onlooker"),
        (e1["onl 25% | softmax a=3"], "ABC softmax α=3, 25 % onlooker"),
        (e3["PSO gbest"], "PSO gbest (ЛР №2)"),
        (e3["PSO lbest ring k=4"], "PSO lbest, кільце k=4 (ЛР №2)"),
    ]:
        x = np.median(z["evals"], axis=0)
        band(ax, z, lab, x=x)
    ax.set_yscale("log")
    ax.set_xlabel("Кількість оцінок цільової функції")
    ax.set_ylabel("best-so-far f(x)")
    ax.set_title(
        "ABC vs PSO за однакового бюджету 200 000 оцінок (медіана та квартилі)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def contour(ax, Z, XX, YY):
    ax.contourf(
        XX,
        YY,
        Z + 1e-3,
        levels=np.logspace(-3, 3.6, 30),
        norm=LogNorm(),
        cmap="viridis",
    )
    ax.plot(1, 1, "w*", ms=14, mec="k", zorder=5)
    ax.set_xlim(LB, UB)
    ax.set_ylim(LB, UB)


def slice_with_path(fname="09_slice_best_path.png", trap_seed=16, good_seed=20):
    """Зріз f(x1, x2, 1, …, 1) для d = 10 і траєкторії найкращого джерела (проєкція на x1, x2):
    типовий прогін і прогін, що застряг у локальному мінімумі."""
    g = np.linspace(LB, UB, 300)
    XX, YY = np.meshgrid(g, g)
    pts = np.ones((XX.size, 10))
    pts[:, 0], pts[:, 1] = XX.ravel(), YY.ravel()
    Z = rosenbrock(pts).reshape(XX.shape)
    fig, ax = plt.subplots(figsize=(7.4, 6))
    contour(ax, Z, XX, YY)
    runs = [
        (
            ABCConfig(onlooker_share=0.25, prob="softmax", alpha=3.0),
            good_seed,
            "white",
            "25 % onlooker, softmax α=3",
        ),
        (
            ABCConfig(onlooker_share=0.75, prob="softmax", alpha=3.0),
            trap_seed,
            "red",
            "75 % onlooker, softmax α=3",
        ),
    ]
    for cfg, seed, col, lab in runs:
        res, snaps = abc(cfg, seed=seed, record_sources=True)
        path = np.array([b for _, b in snaps])
        ax.plot(
            path[:, 0],
            path[:, 1],
            "-",
            color=col,
            lw=1.6,
            label=f"{lab}, seed={seed}: f* = {res.best_f:.2g}",
        )
        ax.scatter(
            path[0, 0], path[0, 1], c=col, marker="o", s=40, edgecolors="k", zorder=6
        )
        ax.scatter(
            path[-1, 0], path[-1, 1], c=col, marker="X", s=90, edgecolors="k", zorder=7
        )
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(
        "Зріз f(x1, x2, 1, …, 1) для d = 10 і шлях найкращого джерела\n(● — t = 0, ✖ — кінець пошуку)",
        fontsize=11,
    )
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def snapshots_2d(fname="10_sources_2d.png", snaps_at=(0, 10, 50, 200)):
    g = np.linspace(LB, UB, 400)
    XX, YY = np.meshgrid(g, g)
    Z = rosenbrock(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
    fig, axes = plt.subplots(
        2, len(snaps_at), figsize=(15, 7.6), sharex=True, sharey=True
    )
    for row, (p, a, name) in enumerate(
        [("classic", 0, "classic"), ("softmax", 3, "softmax α=3")]
    ):
        cfg = ABCConfig(
            dim=2,
            n_bees=40,
            onlooker_share=0.5,
            limit=40,
            prob=p,
            alpha=a,
            max_evals=40 * 201,
        )
        _, snaps = abc(cfg, seed=3, record_sources=True)
        path = np.array([b for _, b in snaps])
        for col, t in enumerate(snaps_at):
            ax = axes[row, col]
            contour(ax, Z, XX, YY)
            ax.plot(path[: t + 1, 0], path[: t + 1, 1], "-", color="white", lw=1.3)
            ax.scatter(
                snaps[t][0][:, 0],
                snaps[t][0][:, 1],
                c="red",
                s=22,
                edgecolors="k",
                linewidths=0.4,
                zorder=4,
            )
            ax.set_title(f"{name}, t = {t}", fontsize=10)
            if row == 1:
                ax.set_xlabel("x1")
            if col == 0:
                ax.set_ylabel("x2")
    fig.suptitle(
        "Джерела нектару на функції Розенброка (d = 2, 20 джерел, 20 onlooker). Біла лінія — шлях найкращого джерела",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=140)
    plt.close(fig)


def make_all():
    e0, e1, e2, e3 = load("E0"), load("E1"), load("E2"), load("E3")
    conv(
        e0,
        ["limit=100", "limit=400", "limit=1000"],
        "E0. Вплив limit на збіжність (classic, 50 % onlooker)",
        "01_convergence_limit.png",
    )
    conv(
        e1,
        ["onl 25% | classic", "onl 50% | classic", "onl 75% | classic"],
        "E1. Вплив частки onlooker-бджіл (classic, 80 бджіл)",
        "02_convergence_onlooker_share.png",
        ["25 % onlooker (SN=60)", "50 % onlooker (SN=40)", "75 % onlooker (SN=20)"],
    )
    conv_prob_by_share(e1)
    boxplot_grid(e1)
    diversity_plot(e1)
    prob_illustration()
    conv(
        {
            "рівномірна ініціалізація": e1["onl 50% | classic"],
            "x_i(0) ∈ [-2.048; -1]": e2["classic | init far"],
            "softmax α=3, x_i(0) ∈ [-2.048; -1]": e2["softmax a=3 | init far"],
        },
        [
            "рівномірна ініціалізація",
            "x_i(0) ∈ [-2.048; -1]",
            "softmax α=3, x_i(0) ∈ [-2.048; -1]",
        ],
        "E2. Чутливість до ініціалізації (50 % onlooker)",
        "07_convergence_init.png",
    )
    pso_comparison(e1, e3)
    slice_with_path()
    snapshots_2d()


if __name__ == "__main__":
    make_all()
