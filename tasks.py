"""Plotting functions for the project 2 comparison of Iris classifiers.

``main.py`` owns the data pipeline: it builds the split, fits the standardiser
and the classifiers and hands over already-fitted objects.  This module only
turns those objects into figures, so nothing here refits a model or touches the
split -- which keeps every panel in a report derived from *one* set of numbers.

Two conventions are shared by all functions:

* the three species always use the same colour and marker, so panels can be
  read side by side;
* all axis labels carry the feature name and unit (cm), because a decision
  region drawn without units cannot be checked against a flower.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

SPECIES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#0072B2", "#D55E00", "#CC79A7")  # colour-blind safe triple
MARKERS = ("o", "s", "^")

LABEL = {
    "x2": "$x_2$ sepal width (cm)",
    "x3": "$x_3$ petal length (cm)",
    "x4": "$x_4$ petal width (cm)",
}
BOUNDARY_COLOR = "#3d3d3d"
TICK = {"labelsize": 8}
AX_LABEL = {"fontsize": 9}
SMALL = {"fontsize": 8}


def _lighten(color, amount=0.80):
    """Blend ``color`` towards white; ``amount`` is the share of white added."""
    return tuple(1.0 - (1.0 - c) * (1.0 - amount) for c in to_rgb(color))


def _limits(values, pad=0.06):
    """Return the observed range of ``values`` widened by ``pad`` of its span."""
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo if hi > lo else 1.0
    return lo - pad * span, hi + pad * span


def _check_labels(y, allowed):
    unknown = sorted(set(np.unique(np.asarray(y, dtype=int)).tolist()) - set(allowed))
    if unknown:
        raise ValueError(f"unexpected class label(s) {unknown}; this function expects {sorted(allowed)}")


def _region_map(ax, xx, yy, region, X, y, title=None, xy_labels=None):
    """Shared renderer: filled predicted labels, dashed boundary, measured dots."""
    xy_labels = xy_labels or (LABEL["x3"], LABEL["x4"])
    levels = np.arange(-0.5, len(SPECIES), 1.0)
    fills = ListedColormap([_lighten(c) for c in CLASS_COLORS])
    ax.contourf(xx, yy, region, levels=levels, cmap=fills,
                norm=BoundaryNorm(levels, fills.N), antialiased=False)
    # a dashed line where the winner changes, drawn from the label grid itself
    ax.contour(xx, yy, region, levels=levels[1:-1], colors=BOUNDARY_COLOR,
               linewidths=1.1, linestyles="--")

    handles, labels = [], []
    for k, name in enumerate(SPECIES):
        keep = y == k
        if not keep.any():
            continue
        ax.scatter(X[keep, 0], X[keep, 1], s=30, marker=MARKERS[k],
                   facecolor=CLASS_COLORS[k], edgecolor="white", linewidth=0.8, zorder=3)
        handles.append(Line2D([], [], linestyle="none", marker=MARKERS[k], markersize=6,
                              markerfacecolor=CLASS_COLORS[k], markeredgecolor="white",
                              label=f"measured {name}"))
        labels.append(f"measured {name}")
    handles.append(Line2D([], [], color=BOUNDARY_COLOR, linestyle="--", linewidth=1.1))
    labels.append("decision boundary")

    ax.set_xlim(float(np.min(xx)), float(np.max(xx)))
    ax.set_ylim(float(np.min(yy)), float(np.max(yy)))
    ax.set_xlabel(xy_labels[0], **AX_LABEL)
    ax.set_ylabel(xy_labels[1], **AX_LABEL)
    ax.tick_params(**TICK)
    ax.legend(handles, labels, loc="upper left", prop={"size": 7.5}, frameon=True,
              framealpha=0.92, edgecolor="#d0d0d0", borderpad=0.4, handlelength=1.6)
    if title:
        ax.set_title(title, fontsize=10, pad=8)
    return ax


# --------------------------------------------------------------------------- #
# Task 1: the two 2-D views on the shared 160 x 120 evaluation grid
# --------------------------------------------------------------------------- #
def plot_regions(ax, xx, yy, region, X, y):
    """TODO A: fill the petal-length/petal-width plane with the predicted label.

    ``region`` already holds class ids (``model.classes_[p.argmax(1)]``), so the
    drawing step never needs the model itself.  ``X`` and ``y`` are the measured
    flowers in the same (raw) units as ``xx``/``yy``.
    """
    region = np.asarray(region)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if region.shape != np.shape(xx) or region.shape != np.shape(yy):
        raise ValueError("region, xx and yy must share one grid shape")
    if X.ndim != 2 or X.shape[1] != 2 or X.shape[0] != y.size:
        raise ValueError("X must be (n, 2) and hold one row per label in y")
    _check_labels(y, range(len(SPECIES)))

    return _region_map(ax, xx, yy, region, X, y,
                       title="Predicted region vs. measured species")


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """TODO B: one probability map per class, all on a fixed 0-1 scale.

    ``probabilities[..., k]`` belongs to ``class_names[k]``; the caller must
    therefore pass the array in the model's ``classes_`` order.
    """
    axes = np.atleast_1d(np.asarray(axes, dtype=object)).ravel()
    probabilities = np.asarray(probabilities, dtype=float)
    expected = (*np.shape(xx), len(class_names))
    if probabilities.shape != expected:
        raise ValueError(f"probabilities must have shape {expected}, got {probabilities.shape}")
    if len(axes) != len(class_names):
        raise ValueError(f"{len(class_names)} class names need {len(class_names)} axes")

    levels = np.linspace(0.0, 1.0, 11)
    winner = np.argmax(probabilities, axis=2)
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        cmap = LinearSegmentedColormap.from_list(f"p_{k}", ["#ffffff", CLASS_COLORS[k % len(CLASS_COLORS)]])
        panel = ax.contourf(xx, yy, probabilities[:, :, k], levels=levels, cmap=cmap,
                            vmin=0.0, vmax=1.0, antialiased=False)
        # the argmax boundary is the same curve the region map shows
        ax.contour(xx, yy, winner, levels=np.arange(-0.5, len(class_names), 1.0)[1:-1],
                   colors=BOUNDARY_COLOR, linewidths=0.8, linestyles=":")

        bar = ax.figure.colorbar(panel, ax=ax, fraction=0.046, pad=0.03, ticks=np.linspace(0, 1, 5))
        bar.ax.tick_params(**TICK)
        bar.outline.set_linewidth(0.5)
        bar.set_label(f"P({name})", **SMALL)

        ax.set_title(f"P({name})", fontsize=10)
        ax.set_xlim(float(np.min(xx)), float(np.max(xx)))
        ax.set_ylim(float(np.min(yy)), float(np.max(yy)))
        ax.set_xlabel(LABEL["x3"], **AX_LABEL)
        ax.set_ylabel(LABEL["x4"], **AX_LABEL)
        ax.tick_params(**TICK)

    axes[0].figure.suptitle("class probabilities with the argmax boundary (dotted)",
                            fontsize=11)
    return axes


# --------------------------------------------------------------------------- #
# Task 2 and 3: the three-feature views, both fitted in raw centimetres
# --------------------------------------------------------------------------- #
def _as_3d(X, y):
    """Check the three-feature arrays and return them as floats and ints."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X must be (n, 3) with columns x2, x3, x4")
    if X.shape[0] != y.size:
        raise ValueError("X and y must describe the same rows")
    return X, y


def _decorate_3d(ax, X):
    (x2lo, x2hi), (x3lo, x3hi), (x4lo, x4hi) = (_limits(X[:, j]) for j in range(3))
    ax.set_xlim(x2lo, x2hi)
    ax.set_ylim(x3lo, x3hi)
    ax.set_zlim(x4lo, x4hi)
    ax.set_xlabel(LABEL["x2"], labelpad=4, **AX_LABEL)
    ax.set_ylabel(LABEL["x3"], labelpad=4, **AX_LABEL)
    ax.set_zlabel(LABEL["x4"], labelpad=5, **AX_LABEL)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(5))
    ax.tick_params(pad=1, **TICK)
    ax.grid(True, alpha=0.35)
    # a cube with a 1 : 1.5 : 1 shape fills the 8 x 6 canvas; the pure data-span
    # aspect is far too flat to read once projected onto a page
    ax.set_box_aspect((1.0, 1.5, 1.0), zoom=1.22)


def _mark_measured(ax, X, y, filled=True, size=30):
    for k in (1, 2):
        keep = y == k
        if not keep.any():
            continue
        kw = dict(facecolor=CLASS_COLORS[k], edgecolor="white", linewidth=0.6) if filled else \
             dict(facecolor="none", edgecolor=CLASS_COLORS[k], linewidth=1.2)
        ax.scatter(X[keep, 0], X[keep, 1], X[keep, 2], s=size, marker=MARKERS[k],
                   label=f"measured {SPECIES[k]}", depthshade=False, **kw)


def plot_boundary_3d(ax, model, X, y):
    """TODO C: the s(x) = 0 surface of the two-class model, in raw units.

    The surface is ``x4 = -(w2*x2 + w3*x3 + b) / w4``.  Because w4 > 0 that plane
    is steep: over the full petal-length range it leaves the petal-width box, so
    only the part of the sheet that stays inside the measured box is drawn.
    """
    X, y = _as_3d(X, y)
    _check_labels(y, (1, 2))
    coef = np.asarray(model.coef_, dtype=float).ravel()
    if coef.size != 3:
        raise ValueError(f"expected 3 coefficients for 3 features, got {coef.size}")
    w2, w3, w4 = coef
    b = float(np.ravel(model.intercept_)[0])
    if abs(w4) < 1e-9:
        raise ValueError("petal-width weight is ~0: the boundary is vertical, not a surface")

    (x2lo, x2hi), (x3lo, x3hi), (x4lo, x4hi) = (_limits(X[:, j]) for j in range(3))
    x2 = np.linspace(x2lo, x2hi, 40)
    t = np.linspace(0.0, 1.0, 40)
    grid2, grid3 = [], []
    for v2 in x2:
        # x3 where the plane leaves the box through the floor and the ceiling
        x3_at = sorted((-(w2 * v2 + w4 * x4lo + b) / w3, -(w2 * v2 + w4 * x4hi + b) / w3))
        lo, hi = max(x3_at[0], x3lo), min(x3_at[1], x3hi)
        grid2.append((v2, lo, hi))
    grid2 = [row for row in grid2 if row[2] > row[1]]
    if len(grid2) < 2:
        raise ValueError("the 0.5 surface never crosses the measured box")
    grid2 = np.asarray(grid2)

    X2 = grid2[:, [0]] * np.ones_like(t)[None, :]
    X3 = grid2[:, [1]] + t[None, :] * (grid2[:, [2]] - grid2[:, [1]])
    X4 = -(w2 * X2 + w3 * X3 + b) / w4

    ax.plot_surface(X2, X3, X4, color="#7f8f9c", alpha=0.32, linewidth=0,
                    antialiased=True, shade=False, rstride=1, cstride=1)
    _mark_measured(ax, X, y)
    _decorate_3d(ax, X)
    ax.view_init(elev=22, azim=-55)
    ax.set_title("$s(x) = 0$ boundary of $P$(virginica) = 0.5", fontsize=10, pad=0)
    ax.legend(loc="upper left", prop={"size": 7.5}, frameon=True, framealpha=0.9,
              edgecolor="#d0d0d0")
    return ax


def plot_probability_3d(ax, model, X, y):
    """TODO D: probe the 3-D feature box on a grid and colour it by P(virginica).

    The probes are *raw* centimetres, so ``predict_proba`` can be called directly.
    ``model.classes_`` is [1, 2] here, therefore virginica is column 2 of the
    result -- not column 3 as in the three-class Task 1 map.
    """
    X, y = _as_3d(X, y)
    _check_labels(y, (1, 2))
    classes = np.asarray(model.classes_).ravel()
    if 2 not in classes:
        raise ValueError("model.classes_ does not contain virginica")
    column = int(np.flatnonzero(classes == 2)[0])

    counts = (11, 15, 11)
    axes_grid = [np.linspace(*_limits(X[:, j], pad=0.02), counts[j]) for j in range(3)]
    g2, g3, g4 = np.meshgrid(*axes_grid, indexing="ij")
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    q = np.asarray(model.predict_proba(probes), dtype=float)[:, column]
    if q.min() < -1e-9 or q.max() > 1 + 1e-9:
        raise ValueError("probabilities outside [0, 1]")
    q = np.clip(q, 0.0, 1.0)

    points = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q, cmap="coolwarm",
                        vmin=0.0, vmax=1.0, s=11, alpha=0.65, linewidths=0,
                        depthshade=False)
    _mark_measured(ax, X, y, filled=False, size=44)
    _decorate_3d(ax, X)
    ax.view_init(elev=22, azim=-55)
    ax.set_title(f"$P$(virginica) at {len(probes)} probes", fontsize=10, pad=0)
    ax.legend(loc="upper left", prop={"size": 7.5}, frameon=True, framealpha=0.9,
              edgecolor="#d0d0d0")

    bar = ax.figure.colorbar(points, ax=ax, fraction=0.025, pad=0.13)
    bar.ax.tick_params(**TICK)
    bar.outline.set_linewidth(0.5)
    bar.set_label("$q = P$(virginica)", **SMALL)
    return ax


# --------------------------------------------------------------------------- #
# Task 4: replay of the stored training states
# --------------------------------------------------------------------------- #
def draw_frame(ax, state, grid, shape, X, y):
    """Redraw the 2-D region map for one saved state, without refitting.

    ``state`` is ``(weights, bias)`` with weights of shape (2, 3) -- two inputs,
    three classes -- and ``grid`` the probe coordinates those weights expect, in
    the same order ``main.py`` builds them, so the axes can be recovered by
    reshaping.  ``X`` must live in the same space as ``grid``, ``y`` holds plain
    class ids.

    The states in ``data/learning_states.npz`` were fitted on standardised
    features, so ``extension.py`` converts each one to centimetres first (divide
    the weights by the feature scale, shift the bias by the feature means) and
    hands both the model and the flowers over in cm.  The frames are therefore
    directly comparable with the Task 1 maps.
    """
    weights, bias = state
    weights = np.asarray(weights, dtype=float)
    bias = np.asarray(bias, dtype=float).ravel()
    grid = np.asarray(grid, dtype=float)
    if weights.ndim != 2 or weights.shape[0] != 2 or bias.size != weights.shape[1]:
        raise ValueError("weights must be (2, n_classes) with one bias per class")
    if grid.ndim != 2 or grid.shape[1] != weights.shape[0]:
        raise ValueError("grid must be (n, 2) in the same order as the weights")
    if int(np.prod(shape)) != grid.shape[0]:
        raise ValueError("shape does not match the number of grid rows")

    scores = grid @ weights + bias
    region = np.argmax(scores, axis=1).reshape(shape)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if X.shape[0] != y.size:
        raise ValueError("X and y must describe the same rows")
    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)
    return _region_map(ax, xx, yy, region, X, y,
                       xy_labels=("$x_3$ petal length (cm)", "$x_4$ petal width (cm)"))
