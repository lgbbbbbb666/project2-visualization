"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    colors = ["#4C72B0", "#DD8452", "#55A868"]  # setosa, versicolor, virginica
    names = ["setosa", "versicolor", "virginica"]

    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=colors,
        alpha=0.35,
    )

    for cls, color, name in zip(range(3), colors, names):
        mask = y == cls
        ax.scatter(
            X[mask, 0], X[mask, 1],
            c=color, s=30, edgecolors="k", linewidths=0.4,
            label=name, zorder=3,
        )

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted class regions")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(title="Observed species", loc="upper left", framealpha=0.9)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    levels = np.linspace(0.0, 1.0, 11)

    for k, name in enumerate(class_names):
        ax = axes[k]
        im = ax.contourf(
            xx, yy, probabilities[..., k],
            levels=levels, vmin=0.0, vmax=1.0, cmap="viridis",
        )
        ax.set_title(f"P({name})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.set_label("Predicted probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 20)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
    X2, X3 = np.meshgrid(x2, x3)
    X4 = -(w2 * X2 + w3 * X3 + b) / w4

    # keep the plane inside the observed petal-width range
    zmin, zmax = X[:, 2].min(), X[:, 2].max()
    X4 = np.where((X4 >= zmin) & (X4 <= zmax), X4, np.nan)

    ax.plot_surface(
        X2, X3, X4,
        alpha=0.30, color="gray", edgecolor="none",
    )

    names = {1: "versicolor", 2: "virginica"}
    colors = {1: "#DD8452", 2: "#55A868"}
    for cls in [1, 2]:
        m = y == cls
        ax.scatter(
            X[m, 0], X[m, 1], X[m, 2],
            c=colors[cls], s=20, edgecolors="k", linewidths=0.3,
            label=names[cls], depthshade=False,
        )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Decision plane P(virginica)=0.5")
    ax.legend(loc="upper left")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)

    X2, X3, X4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.c_[X2.ravel(), X3.ravel(), X4.ravel()]

    # model.classes_ == [1, 2] -> column 1 is P(virginica)
    q = model.predict_proba(probes)[:, 1]

    sc = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2],
        c=q, cmap="viridis", vmin=0.0, vmax=1.0,
        s=6, alpha=0.55, depthshade=False,
    )
    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label("P(virginica)")

    names = {1: "versicolor", 2: "virginica"}
    colors = {1: "#DD8452", 2: "#55A868"}
    for cls in [1, 2]:
        m = y == cls
        ax.scatter(
            X[m, 0], X[m, 1], X[m, 2],
            c=colors[cls], s=25, edgecolors="k", linewidths=0.4,
            label=names[cls], depthshade=False,
        )

    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.legend(loc="upper left")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")