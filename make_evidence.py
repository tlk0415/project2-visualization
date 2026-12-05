"""Recompute every number that the report quotes, and write them to evidence/.

The report must not cite figures copied from the slides, so each value printed
here is produced from the same objects ``main.py`` builds.  Run::

    python make_evidence.py

The result is ``evidence/metrics.json``; the console prints a short digest.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import PIL
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

import extension

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "evidence"
SPECIES = ("setosa", "versicolor", "virginica")


def grid_points():
    """The same 160 x 120 lattice main.py evaluates the three-class models on."""
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def region_of(model, scaler, grid):
    p = model.predict_proba(scaler.transform(grid))
    return model.classes_[p.argmax(axis=1)]


def errors_of(model, X, y, rows, scaler, measurements):
    proba = model.predict_proba(scaler.transform(X[rows]))
    pred = model.classes_[proba.argmax(axis=1)]
    wrong = np.flatnonzero(pred != y[rows])
    detail = []
    for i in wrong:
        row = rows[i]
        detail.append({
            "flower_row": int(row),
            "true": SPECIES[y[row]],
            "predicted": SPECIES[pred[i]],
            "p_true": round(float(proba[i, list(model.classes_).index(y[row])]), 4),
            "p_predicted": round(float(proba[i].max()), 4),
            "measurements_cm": [round(float(v), 2) for v in measurements[row]],
        })
    return detail


def main():
    t0 = time.perf_counter()
    iris, X, y, train, val, scaler = extension.iris_split()
    xx, yy, grid = grid_points()

    logistic = LogisticRegression(max_iter=500).fit(scaler.transform(X[train]), y[train])
    forest = RandomForestClassifier(n_estimators=100, random_state=42).fit(
        scaler.transform(X[train]), y[train])

    out = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit_learn": sklearn.__version__,
            "pillow": PIL.__version__,
        },
        "data": {
            "n": int(len(y)),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "classes": list(SPECIES),
            "feature_columns_used": ["petal length x3 (cm)", "petal width x4 (cm)"],
            "grid": {"shape": [int(xx.shape[0]), int(xx.shape[1])], "n": int(grid.shape[0]),
                     "x3": [float(xx.min()), float(xx.max())],
                     "x4": [float(yy.min()), float(yy.max())]},
        },
        "task1": {},
    }

    regions = {}
    for name, model in (("logistic", logistic), ("forest", forest)):
        proba_val = model.predict_proba(scaler.transform(X[val]))
        pred_val = model.classes_[proba_val.argmax(axis=1)]
        cm = confusion_matrix(y[val], pred_val, labels=[0, 1, 2])
        regions[name] = region_of(model, scaler, grid)
        probe = model.predict_proba(scaler.transform(np.array([[5.0, 1.2]])))[0]
        out["task1"][name] = {
            "val_accuracy": round(float((pred_val == y[val]).mean()), 4),
            "val_correct": int((pred_val == y[val]).sum()),
            "val_n": int(len(val)),
            "train_accuracy": round(float(model.score(scaler.transform(X[train]), y[train])), 4),
            "confusion_matrix_val": cm.tolist(),
            "per_class_recall_val": [round(float(cm[k, k] / cm[k].sum()), 3) for k in range(3)],
            "probe_A_5.0_1.2": {"p": [round(float(v), 4) for v in probe],
                                "label": SPECIES[int(model.classes_[probe.argmax()])]},
            "val_errors": errors_of(model, X, y, val, scaler, iris.data),
            "setosa_predicted_where_petal_length_exceeds": {
                # every setosa in the data has petal length <= 1.9 cm, so anything
                # predicted setosa past 4.8 cm is a model artefact, not a flower
                "threshold_cm": 4.8,
                "grid_fraction": round(float(np.mean(
                    (regions[name] == 0) & (grid[:, 0] > 4.8))), 4),
            },
        }

    disagree = float(np.mean(regions["logistic"] != regions["forest"]))
    in_box = ((grid[:, 0] >= X[:, 0].min()) & (grid[:, 0] <= X[:, 0].max())
              & (grid[:, 1] >= X[:, 1].min()) & (grid[:, 1] <= X[:, 1].max()))
    disagree_box = float(np.mean(regions["logistic"][in_box] != regions["forest"][in_box]))
    both_wrong = set(e["flower_row"] for e in out["task1"]["logistic"]["val_errors"]) & \
        set(e["flower_row"] for e in out["task1"]["forest"]["val_errors"])
    out["task1"]["agreement"] = {
        "grid_disagreement_fraction": round(disagree, 4),
        "grid_disagreement_inside_data_box": round(disagree_box, 4),
        "grid_disagreement_points": int(round(disagree * grid.shape[0])),
        "shared_val_errors": sorted(int(i) for i in both_wrong),
        "setosa_region_area_fraction": {
            name: round(float(np.mean(regions[name] == 0)), 4) for name in regions},
    }

    # ---- Task 2 / 3: the two-class model on three features ----
    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    w2, w3, w4 = (float(v) for v in model3.coef_[0])
    b = float(model3.intercept_[0])

    counts = (11, 15, 11)
    axes_grid = []
    for j, n in enumerate(counts):
        lo, hi = X3[:, j].min() - 0.02 * (X3[:, j].max() - X3[:, j].min()), \
            X3[:, j].max() + 0.02 * (X3[:, j].max() - X3[:, j].min())
        axes_grid.append(np.linspace(lo, hi, n))
    g2, g3, g4 = np.meshgrid(*axes_grid, indexing="ij")
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    q = model3.predict_proba(probes)[:, list(model3.classes_).index(2)]

    out["task2"] = {
        "coef": {"w2_sepal": round(w2, 6), "w3_petal_length": round(w3, 6),
                 "w4_petal_width": round(w4, 6)},
        "intercept": round(b, 6),
        "accuracy_on_100_flowers": round(float(model3.score(X3, y3)), 4),
        "x4_boundary_at_x2_3_x3_5": round(-(w2 * 3 + w3 * 5 + b) / w4, 5),
        "q_at_x4_1.20": round(float(model3.predict_proba([[3.0, 5.0, 1.20]])[0, 1]), 4),
        "q_at_x4_1.90": round(float(model3.predict_proba([[3.0, 5.0, 1.90]])[0, 1]), 4),
        "observed_ranges": {name: [round(float(X3[:, j].min()), 2), round(float(X3[:, j].max()), 2)]
                            for j, name in enumerate(["x2", "x3", "x4"])},
    }
    out["task3"] = {
        "n_probes": int(len(probes)),
        "grid_counts": list(counts),
        "q_column_index": int(list(model3.classes_).index(2)),
        "classes": [int(c) for c in model3.classes_],
        "q_min": round(float(q.min()), 4),
        "q_max": round(float(q.max()), 4),
        "fraction_q_below_0.1": round(float(np.mean(q < 0.1)), 3),
        "fraction_q_above_0.9": round(float(np.mean(q > 0.9)), 3),
        "fraction_q_between_0.4_0.6": round(float(np.mean((q > 0.4) & (q < 0.6))), 3),
    }

    # ---- Task 4: replay ----
    weights, biases = extension.load_states()
    epoch, train_acc, val_acc = extension.load_history()
    replayed = {str(e): {"train": round(extension.recompute_accuracy(
        weights[e], biases[e], scaler, X[train], y[train]), 4),
        "val": round(extension.recompute_accuracy(weights[e], biases[e], scaler, X[val], y[val]), 4)}
        for e in extension.CHECKPOINTS}
    best = int(np.argmax(val_acc))
    out["task4"] = {
        "n_states": int(weights.shape[0]),
        "n_epochs": int(len(epoch)),
        "n_frames": (int(epoch[-1]) - int(epoch[0])) // extension.FRAME_STEP + 1,
        "fps": extension.FPS,
        "log_final": {"train": round(float(train_acc[-1]), 4), "val": round(float(val_acc[-1]), 4)},
        "log_best_val": {"epoch": best, "val": round(float(val_acc[best]), 4),
                         "correct": int(round(val_acc[best] * len(val)))},
        "val_floor_after_epoch_100": round(float(val_acc[100:].min()), 4),
        "recomputed_from_states": replayed,
        "n_trainable_parameters": int(weights.shape[1] * weights.shape[2] + biases.shape[1]),
    }

    out["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    out["runtime_note"] = "wall time of this script; figure timings are in README.md"
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                          encoding="utf-8")

    print(f"task1  logistic {out['task1']['logistic']['val_accuracy']:.4f} "
          f"({out['task1']['logistic']['val_correct']}/{len(val)})  "
          f"forest {out['task1']['forest']['val_accuracy']:.4f} "
          f"({out['task1']['forest']['val_correct']}/{len(val)})")
    print(f"       grid disagreement {disagree:.2%}  shared errors {sorted(both_wrong)}")
    print(f"task2  boundary x4 at (3,5) = {out['task2']['x4_boundary_at_x2_3_x3_5']:.4f} "
          f"acc {out['task2']['accuracy_on_100_flowers']:.2%}")
    print(f"task3  {out['task3']['n_probes']} probes  q in "
          f"[{out['task3']['q_min']:.3f}, {out['task3']['q_max']:.3f}]")
    print(f"task4  final val {out['task4']['log_final']['val']:.4f}  "
          f"best val {out['task4']['log_best_val']['val']:.4f} at epoch "
          f"{out['task4']['log_best_val']['epoch']}")
    print(f"wrote {OUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()

