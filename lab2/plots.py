"""
Графіки та візуалізація для ЛР №2 (PSO, Розенброк).
  * збіжність best-so-far (медіана + міжквартильний діапазон за серією прогонів);
  * boxplot кінцевих значень;
  * різноманіття рою;
  * 2D-зріз функції з траєкторіями частинок (gbest vs lbest) + анімація GIF.
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import LogNorm
from pso import PSOConfig, pso, rosenbrock

OUT = "outputs"
RES = "results"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def load(ex):
    data = {}
    for p in sorted(glob.glob(os.path.join(RES, f"{ex}_*.npz"))):
        z = np.load(p, allow_pickle=True)
        data[str(z["name"])] = z
    return data


def conv_plot(data, title, fname, order=None, log=True):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    keys = order or list(data)
    for k in keys:
        h = data[k]["history"]
        it = np.arange(h.shape[1])
        med = np.median(h, axis=0)
        q1, q3 = np.percentile(h, [25, 75], axis=0)
        (line,) = ax.plot(it, med, lw=2, label=k)
        ax.fill_between(it, q1, q3, color=line.get_color(), alpha=0.18)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Ітерація")
    ax.set_ylabel("best-so-far f(x)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def box_plot(data, title, fname, order=None):
    keys = order or list(data)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    vals = [data[k]["best_f"] for k in keys]
    ax.boxplot(vals, tick_labels=keys, showfliers=True)
    for i, v in enumerate(vals, 1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(v)), v, s=12, alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Кінцеве f(x), 30 прогонів")
    ax.axhline(3.986, ls="--", c="gray", lw=1)
    ax.text(0.55, 3.986 * 1.25, "локальний мінімум f ≈ 3.99", color="gray", fontsize=9)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def diversity_plot(data, fname, order=None):
    keys = order or list(data)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k in keys:
        dv = np.median(data[k]["diversity"], axis=0)
        ax.plot(dv, lw=2, label=k)
    ax.set_yscale("log")
    ax.set_xlabel("Ітерація")
    ax.set_ylabel("Середня відстань до центру рою")
    ax.set_title("Різноманіття рою (медіана за 30 прогонами)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2D-візуалізація траєкторій
# --------------------------------------------------------------------------
LB, UB = -2.048, 2.048


def surface():
    g = np.linspace(LB, UB, 400)
    XX, YY = np.meshgrid(g, g)
    Z = rosenbrock(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
    return XX, YY, Z


def run_2d(topology, seed=3, iters=150, n=20):
    cfg = PSOConfig(
        dim=2,
        n_particles=n,
        max_iter=iters,
        topology=topology,
        ring_k=2,
        inertia="const",
        w=0.7298,
        c1=1.49618,
        c2=1.49618,
        vmax_frac=0.2,
    )
    res, pos = pso(cfg, seed=seed, record_positions=True)
    # траєкторія найкращої точки рою по ітераціях (для лінії)
    return res, pos


def trajectories_figure(fname="06_trajectories_2d.png", snaps=(0, 10, 40, 150)):
    """Положення рою в кілька моментів часу + шлях найкращої точки (gbest vs lbest)."""
    XX, YY, Z = surface()
    fig, axes = plt.subplots(2, len(snaps), figsize=(15, 7.6), sharex=True, sharey=True)
    for row, (topo, name) in enumerate(
        [("gbest", "gbest"), ("ring", "lbest (кільце, k=2)")]
    ):
        _, pos = run_2d(topo)
        F = np.array([rosenbrock(p) for p in pos])
        best_path = np.array([pos[t][np.argmin(F[t])] for t in range(len(pos))])
        for col, t in enumerate(snaps):
            ax = axes[row, col]
            ax.contourf(
                XX,
                YY,
                Z + 1e-3,
                levels=np.logspace(-3, 3.6, 30),
                norm=LogNorm(),
                cmap="viridis",
            )
            ax.plot(
                best_path[: t + 1, 0],
                best_path[: t + 1, 1],
                "-",
                color="white",
                lw=1.2,
                alpha=0.9,
            )
            ax.scatter(
                pos[t, :, 0],
                pos[t, :, 1],
                c="red",
                s=22,
                edgecolors="k",
                linewidths=0.4,
                zorder=3,
            )
            ax.plot(1, 1, "w*", ms=14, mec="k", zorder=4)
            ax.set_xlim(LB, UB)
            ax.set_ylim(LB, UB)
            ax.set_title(f"{name}, t = {t}", fontsize=10)
            if row == 1:
                ax.set_xlabel("x1")
            if col == 0:
                ax.set_ylabel("x2")
    fig.suptitle(
        "Рух рою на функції Розенброка (d = 2, 20 частинок). Біла лінія — шлях найкращої частинки ітерації",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=140)
    plt.close(fig)


def slice_figure(best_x, fname="05_slice_10d.png"):
    """Зріз 10-вимірної функції по (x1, x2); інші координати = 1 (глобальний мінімум)."""
    g = np.linspace(LB, UB, 300)
    XX, YY = np.meshgrid(g, g)
    pts = np.ones((XX.size, 10))
    pts[:, 0], pts[:, 1] = XX.ravel(), YY.ravel()
    Z = rosenbrock(pts).reshape(XX.shape)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    cs = ax.contourf(
        XX,
        YY,
        Z + 1e-3,
        levels=np.logspace(-3, 3.6, 30),
        norm=LogNorm(),
        cmap="viridis",
    )
    cb = fig.colorbar(cs, ax=ax, label="f(x)  (лог. шкала)")
    cb.set_ticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
    cb.set_ticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1000"])
    ax.plot(1, 1, "w*", ms=16, mec="k", label="x* = (1, …, 1)")
    ax.plot(best_x[0], best_x[1], "rx", ms=12, mew=2, label="знайдено PSO")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Зріз f(x1, x2, 1, …, 1) для d = 10")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def animation_gif(fname="pso_animation.gif", frames=80):
    XX, YY, Z = surface()
    data = {t: run_2d(t, iters=frames) for t in ["gbest", "ring"]}
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.8),
        gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.3},
    )
    scat, ttl = {}, {}
    for ax, t, name in [
        (axes[0], "gbest", "gbest"),
        (axes[1], "ring", "lbest (кільце)"),
    ]:
        ax.contourf(
            XX,
            YY,
            Z + 1e-3,
            levels=np.logspace(-3, 3.6, 30),
            norm=LogNorm(),
            cmap="viridis",
        )
        ax.plot(1, 1, "w*", ms=14, mec="k")
        scat[t] = ax.scatter([], [], c="red", s=20, edgecolors="k", linewidths=0.4)
        ttl[t] = ax.set_title(name)
        ax.set_xlim(LB, UB)
        ax.set_ylim(LB, UB)
    ax3 = axes[2]
    lines = {}
    for t, name in [("gbest", "gbest"), ("ring", "lbest (кільце)")]:
        (lines[t],) = ax3.plot([], [], lw=2, label=name)
    ax3.set_yscale("log")
    ax3.set_xlim(0, frames)
    hmin = min(data[t][0].history.min() for t in data)
    hmax = max(data[t][0].history.max() for t in data)
    ax3.set_ylim(max(hmin * 0.5, 1e-12), hmax * 2)
    ax3.set_xlabel("Ітерація")
    ax3.set_ylabel("best-so-far f")
    ax3.legend()
    ax3.set_title("Збіжність")

    def update(i):
        for t, name in [("gbest", "gbest"), ("ring", "lbest (кільце)")]:
            res, pos = data[t]
            scat[t].set_offsets(pos[i])
            ttl[t].set_text(f"{name}, ітерація {i}")
            lines[t].set_data(np.arange(i + 1), res.history[: i + 1])
        return list(scat.values()) + list(lines.values())

    anim = animation.FuncAnimation(fig, update, frames=frames + 1, interval=120)
    anim.save(os.path.join(OUT, fname), writer=animation.PillowWriter(fps=8))
    update(frames)
    fig.savefig(os.path.join(OUT, "07_animation_last_frame.png"), dpi=110)
    plt.close(fig)


def make_all():
    e1, e2, e3 = load("E1"), load("E2"), load("E3")
    order1 = ["gbest", "lbest ring k=2", "lbest ring k=4"]
    conv_plot(
        e1,
        "E1. Збіжність: gbest vs lbest (медіана, заливка — квартилі Q1–Q3)",
        "01_convergence_topology.png",
        order1,
    )
    box_plot(
        e1,
        "E1. Розподіл кінцевих значень f за 30 прогонами",
        "02_boxplot_topology.png",
        order1,
    )
    diversity_plot(e1, "03_diversity_topology.png", order1)
    conv_plot(
        e2,
        "E2. Вплив схеми інерції ω(t) (медіана за 30 прогонами)",
        "04_convergence_inertia.png",
    )
    conv_plot(
        e3,
        "E3. Ініціалізація далеко від оптимуму, x_i ∈ [-2.048; -1]",
        "08_convergence_init_far.png",
    )
    best = e1["lbest ring k=4"]
    slice_figure(best["best_x"][int(np.argmin(best["best_f"]))])
    trajectories_figure()
    animation_gif()


if __name__ == "__main__":
    make_all()
