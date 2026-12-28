"""Draw the two confusion matrices next to each other (Figure 1 of the paper).

Each cell gives the number of windows and its share of the row. The shading follows
the share. The figure needs only the table ``confusion_matrix.csv`` that
``evaluate.py`` writes.

Example:
    python scripts/plot_confusion_matrices.py \\
        --table example/outputs/evaluation/test/confusion_matrix.csv \\
        --output example/outputs/confusion_matrices.png
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import get_font_names
from matplotlib.image import AxesImage

from driving_events.constants import CLASS_NAMES, FEATURE_SETS

# Sizes in millimetres, chosen so that the figure fits the text width of the paper.
MM_PER_INCH = 25.4
FIGURE_SIZE = (165, 69)
PANEL_SIZE = (57, 48)
PANEL_LEFT_EDGES = (28, 89.5)
PANEL_BOTTOM = 14.5

# The first of these fonts that is installed is used. Liberation Sans, common on Linux,
# has the same letter widths as Arial.
FONTS = ("Arial", "Liberation Sans", "DejaVu Sans")


def main() -> None:
    """Read the command line and save the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--table", type=Path, required=True, help="confusion_matrix.csv to draw"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="PNG, PDF or SVG file to write"
    )
    arguments = parser.parse_args()

    table = pd.read_csv(arguments.table)
    if set(table["features"]) != set(FEATURE_SETS):
        raise ValueError(f"{arguments.table} must contain both feature sets")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    draw_figure(table).savefig(arguments.output, dpi=600, facecolor="white")


def draw_figure(table: pd.DataFrame) -> Figure:
    """Draw one panel per feature set and a shared colour bar."""
    installed = get_font_names()
    matplotlib.rcParams.update(
        {
            "font.family": [font for font in FONTS if font in installed],
            "font.size": 8,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
        }
    )
    width, height = FIGURE_SIZE
    figure = Figure(figsize=(width / MM_PER_INCH, height / MM_PER_INCH))

    def add_axes(left: float, axes_width: float) -> Axes:
        """Add axes with the height of a panel; sizes are in millimetres."""
        bottom, axes_height = PANEL_BOTTOM / height, PANEL_SIZE[1] / height
        return figure.add_axes([left / width, bottom, axes_width / width, axes_height])

    panels = zip("ab", FEATURE_SETS.items(), PANEL_LEFT_EDGES)
    for letter, (name, title), left in panels:
        rows = table[table["features"] == name].set_index("label")
        counts = rows.loc[list(CLASS_NAMES), list(CLASS_NAMES)].to_numpy()
        axes = add_axes(left, PANEL_SIZE[0])
        image = draw_panel(axes, counts, show_labels=letter == "a")
        axes.set_title(
            f"({letter}) {title} + XGBoost", fontsize=9, fontweight="bold", pad=4
        )

    bar = figure.colorbar(image, cax=add_axes(150, 3), ticks=range(0, 101, 20))
    bar.set_label("Row percentage (%)", fontsize=8.5, labelpad=3)
    bar.ax.tick_params(labelsize=7.5, length=2.5, width=0.6, pad=2)
    bar.outline.set_linewidth(0.6)
    return figure


def draw_panel(axes: Axes, counts: np.ndarray, show_labels: bool) -> AxesImage:
    """Draw one confusion matrix; only the left panel names its rows."""
    windows = counts.sum(axis=1)
    shares = 100 * counts / windows[:, None]
    image = axes.imshow(
        shares, cmap="Blues", vmin=0, vmax=100, aspect="auto", interpolation="nearest"
    )
    for (row, column), count in np.ndenumerate(counts):
        write_cell(axes, row, column, count, shares[row, column])

    names = list(CLASS_NAMES.values())
    positions = range(len(names))
    wrapped = [name.replace(" ", "\n").replace("-", "-\n") for name in names]
    axes.set_xticks(positions, wrapped, fontsize=7.5)
    row_names = [f"{name}\nn = {n}" for name, n in zip(names, windows)]
    axes.set_yticks(positions, row_names if show_labels else [""] * 5, fontsize=7.5)
    axes.tick_params(length=2.5, width=0.6, pad=2)
    axes.set_xlabel("Predicted label", fontsize=8.5, labelpad=3)
    if show_labels:
        axes.set_ylabel("Provisional primary label", fontsize=8.5, labelpad=3)
    return image


def write_cell(axes: Axes, row: int, column: int, count: int, share: float) -> None:
    """Write the count and the row percentage; dark cells get white text."""
    dark = share > 50
    style = {"ha": "center", "va": "center", "color": "white" if dark else "black"}
    if count == 0:
        axes.text(column, row, "0", fontsize=8.5, **style)
        return
    axes.text(column, row - 0.15, str(count), fontsize=9.5, fontweight="bold", **style)
    weight = "bold" if dark else "normal"
    percentage = f"{share:.0f}%"
    axes.text(column, row + 0.24, percentage, fontsize=7.5, fontweight=weight, **style)


if __name__ == "__main__":
    main()
