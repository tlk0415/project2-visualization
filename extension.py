"""Task 4: replay the saved training states as an animation.

The starter pack ships ``data/learning_states.npz`` (301 states, i.e. epochs
0...300) and ``data/learning_history.csv``.  Nothing is retrained here: every
frame is drawn from the stored ``(W, b)`` pair with :func:`tasks.draw_frame`, so
the replay shows exactly the model that produced the log.

Three artefacts are written to ``outputs/``:

``learning_replay.gif``   region map + accuracy curves, one frame every 5 epochs
``learning_accuracy.png`` the two logged curves with the three checkpoints marked
``learning_frames.png``   side by side snapshots at epochs 0, 15 and 300

Run ``python extension.py`` (add ``--check`` to only print the verification).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tasks

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CHECKPOINTS = (0, 15, 300)
FRAME_STEP = 5
FPS = 8


def iris_split():
    """Rebuild the split of ``main.py`` so the states map onto the same flowers."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    return iris, X, y, train, val, StandardScaler().fit(X[train])


def load_history():
    with (DATA / "learning_history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # the log is written with full float precision, e.g. "2.990000000000000000e+02"
    epoch = np.array([int(round(float(r["epoch"]))) for r in rows])
    train_acc = np.array([float(r["train_accuracy"]) for r in rows])
    val_acc = np.array([float(r["val_accuracy"]) for r in rows])
    return epoch, train_acc, val_acc


def load_states():
    with np.load(DATA / "learning_states.npz") as bundle:
        return bundle["weights"], bundle["biases"]


def recompute_accuracy(weights, bias, scaler, X, y):
    """Score one stored state on a raw-unit feature matrix."""
    scores = scaler.transform(X) @ weights + bias
    return float(np.mean(np.argmax(scores, axis=1) == y))


def to_centimetres(weights, bias, scaler):
    """Rewrite a state fitted on standardised features into raw centimetres.

    With ``z = (x - mu) / sigma`` the score ``z @ W + b`` becomes
    ``x @ (W / sigma) + (b - (mu / sigma) @ W)``, so the same decision function
    can be evaluated on the untouched measurements.  This is what lets the
    replay be drawn on the same axes as the Task 1 maps.
    """
    sigma = scaler.scale_[:, None]
    shift = (scaler.mean_ / scaler.scale_) @ np.asarray(weights, dtype=float)
    return np.asarray(weights, dtype=float) / sigma, np.asarray(bias, dtype=float) - shift


def check(states, scaler, X, y, train, val, history):
    _, train_acc, val_acc = history
    print(f"{'epoch':>5} {'train(re)':>10} {'train(csv)':>10} {'val(re)':>8} {'val(csv)':>9}  ok")
    for e in CHECKPOINTS:
        w, b = states[0][e], states[1][e]
        tr = recompute_accuracy(w, b, scaler, X[train], y[train])
        va = recompute_accuracy(w, b, scaler, X[val], y[val])
        ok = np.isclose(tr, train_acc[e], atol=1e-9) and np.isclose(va, val_acc[e], atol=1e-9)
        # the cm-space rewrite must agree with the standardised scores everywhere
        w_cm, b_cm = to_centimetres(w, b, scaler)
        s_std = scaler.transform(X) @ w + b
        s_cm = X @ w_cm + b_cm
        ok = ok and np.allclose(s_std, s_cm, atol=1e-9)
        print(f"{e:5d} {tr:10.3f} {train_acc[e]:10.3f} {va:8.3f} {val_acc[e]:9.3f}  {ok}")
    print(f"epochs {len(train_acc)}  val flowers {len(val)}  final val {val_acc[-1]:.4f} "
          f"= {int(round(val_acc[-1] * len(val)))}/{len(val)}")


def plot_curves(ax, epoch, train_acc, val_acc):
    ax.plot(epoch, train_acc * 100, color="#0072B2", linewidth=1.6, label="train (105 flowers)")
    ax.plot(epoch, val_acc * 100, color="#D55E00", linewidth=1.6, label="validation (45 flowers)")
    for e in CHECKPOINTS:
        ax.axvline(e, color="#9a9a9a", linewidth=0.8, linestyle=":")
        right_edge = e > 0.9 * epoch[-1]
        ax.annotate(f"e{e}\n{val_acc[e] * 100:.1f}%", (e, val_acc[e] * 100),
                    textcoords="offset points",
                    xytext=(-6, -24) if right_edge else (4, -24),
                    ha="right" if right_edge else "left",
                    fontsize=7, color="#555555")
    ax.set_xlabel("epoch", fontsize=9)
    ax.set_ylabel("accuracy (%)", fontsize=9)
    ax.set_xlim(epoch[0], epoch[-1])
    ax.set_ylim(15, 102)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", prop={"size": 7.5}, frameon=True, framealpha=0.9)


def plot_frames(frames, pretty):
    """Snapshot gallery: one panel per requested epoch."""
    fig, axes = plt.subplots(1, len(frames), figsize=(4.6 * len(frames), 3.9),
                             layout="constrained")
    for ax, e in zip(np.atleast_1d(axes), frames):
        pretty(ax, e)
    fig.savefig(OUT / "learning_frames.png", dpi=160)
    plt.close(fig)
    print("SAVED learning_frames.png")


def render(epoch, train_acc, val_acc, weights, biases, scaler, grid, shape, X, y):
    """Draw the gallery, the GIF and the curve figure.

    ``grid`` holds the raw centimetre probes of ``main.py`` and ``X`` the measured
    flowers in the same units; the stored states are rewritten into that space
    per epoch, so every frame shares the axes of the Task 1 maps.
    """
    def pretty(ax, e):
        tasks.draw_frame(ax, to_centimetres(weights[e], biases[e], scaler), grid, shape, X, y)
        ax.set_title(f"epoch {e}   train {train_acc[e] * 100:.1f}%   val {val_acc[e] * 100:.1f}%",
                     fontsize=9.5)

    plot_frames(CHECKPOINTS, pretty)

    # --- the animation: region map on the left, the two curves on the right ---
    fig = plt.figure(figsize=(9.2, 4.4), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(1.15, 1))
    curve_ax = right
    writer = PillowWriter(fps=FPS)
    with writer.saving(fig, OUT / "learning_replay.gif", dpi=100):
        for e in range(epoch[0], epoch[-1] + 1, FRAME_STEP):
            left.clear()
            curve_ax.clear()
            pretty(left, e)
            plot_curves(curve_ax, epoch, train_acc, val_acc)
            curve_ax.axvline(e, color="#333333", linewidth=1.0)
            curve_ax.plot(e, train_acc[e] * 100, "o", color="#0072B2", markersize=4)
            curve_ax.plot(e, val_acc[e] * 100, "o", color="#D55E00", markersize=4)
            curve_ax.set_title(f"epoch {e}   train {train_acc[e] * 100:.1f}%   "
                               f"val {val_acc[e] * 100:.1f}%", fontsize=9.5)
            writer.grab_frame()
    plt.close(fig)
    print(f"SAVED learning_replay.gif ({(epoch[-1] - epoch[0]) // FRAME_STEP + 1} frames)")

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    plot_curves(ax, epoch, train_acc, val_acc)
    ax.set_title("training log replayed from the saved states", fontsize=10)
    fig.savefig(OUT / "learning_accuracy.png", dpi=160)
    plt.close(fig)
    print("SAVED learning_accuracy.png")


def main(check_only=False):
    OUT.mkdir(exist_ok=True)
    iris, X, y, train, val, scaler = iris_split()
    weights, biases = load_states()
    history = load_history()
    epoch, train_acc, val_acc = history

    if len(epoch) != weights.shape[0]:
        raise SystemExit(f"{len(epoch)} logged epochs but {weights.shape[0]} stored states")
    check((weights, biases), scaler, X, y, train, val, history)
    if check_only:
        return

    # the same 160 x 120 centimetre grid as main.py
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    render(epoch, train_acc, val_acc, weights, biases, scaler, grid, xx.shape, X, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only verify the saved states")
    args = parser.parse_args()
    main(check_only=args.check)
