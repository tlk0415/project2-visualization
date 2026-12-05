"""Build the report figures from the run artifacts.

The PNGs in ``outputs/`` are drawn for a screen (they carry generous white
margins so that titles and colourbars never clip).  For print they are
cropped to their ink and re-saved in ``report/figs/``; nothing is rescaled,
so the figure content is exactly what ``main.py`` and ``extension.py`` drew.

Run from the project root::

    python report/make_figs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIGS = Path(__file__).resolve().parent / "figs"

# name in report/figs  ->  file in outputs/
SOURCES = {
    "task1_logistic_regions": "logistic_regions.png",
    "task1_forest_regions": "forest_regions.png",
    "task1_logistic_probabilities": "logistic_probabilities.png",
    "task2_boundary_3d": "boundary_3d.png",
    "task3_probability_3d": "probability_3d.png",
    "task4_learning_frames": "learning_frames.png",
    "task4_accuracy": "learning_accuracy.png",
}

WHITE = 250  # a channel counts as "ink" below this value
PAD = 6  # pixels of white kept around the ink


def trim(image: Image.Image) -> Image.Image:
    """Crop uniform white margins, keeping a small pad."""
    rgb = image.convert("RGB")
    ink = np.asarray(rgb).min(axis=2) < WHITE  # darkest channel is "ink"
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        raise ValueError("figure looks blank")
    top = max(rows[0] - PAD, 0)
    bottom = min(rows[-1] + PAD + 1, rgb.height)
    left = max(cols[0] - PAD, 0)
    right = min(cols[-1] + PAD + 1, rgb.width)
    return rgb.crop((left, top, right, bottom))


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for name, filename in SOURCES.items():
        source = OUTPUTS / filename
        if not source.exists():
            raise SystemExit(f"missing {source} — run main.py / extension.py first")
        cropped = trim(Image.open(source))
        target = FIGS / f"{name}.png"
        cropped.save(target, optimize=True)
        print(f"{name:32s} {cropped.width:5d}x{cropped.height:5d} "
              f"aspect {cropped.width / cropped.height:5.2f}  -> {target.name}")


if __name__ == "__main__":
    main()
