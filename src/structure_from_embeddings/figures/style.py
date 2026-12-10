"""The one style of the package's figures: matplotlib through ``require``, axes and saving.

Every figure is written by ``save`` as a PNG at ``FIGURE_DPI``, with the
package and its version (``Software``) and the command that drew it
(``Source``) in the PNG metadata. Colours come from ``base.palette``.
Matplotlib is imported lazily with the non-interactive backend.

The compact figures (the study area, the hazard and update maps and their
charts, 6.5 inches wide) are drawn inside ``compact_style``: Segoe UI when
installed, else DejaVu Sans, small type in ink and muted chrome
(``COMPACT_RC``). The other figures keep matplotlib's own sizes. The parts
of a map figure (``frame``, ``map_panel``, ``scale_bar``, ``north_arrow``,
``swatch``, ``bottom_legends``) and of a chart (``style_axes``) are here.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..base.files import atomic_path
from ..base.optional import require
from ..base.palette import AXIS, GRID, INK, INK2, MUTED, SURFACE

FIGURE_DPI = 300
# first installed family wins; DejaVu Sans ships with matplotlib
FONT_FAMILIES = ("Segoe UI", "DejaVu Sans")
COMPACT_RC = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.labelcolor": INK2, "text.color": INK, "savefig.dpi": FIGURE_DPI, "figure.dpi": 100,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.columnspacing": 1.4,
}


def pyplot() -> Any:
    """``matplotlib.pyplot`` on the non-interactive backend, or a MissingDependencyError naming the extra."""
    matplotlib = require("matplotlib", extra="figures", feature="the figures")
    matplotlib.use("Agg")
    return require("matplotlib.pyplot", extra="figures", feature="the figures")


def font_family() -> str:
    """The first of ``FONT_FAMILIES`` that matplotlib finds installed."""
    pyplot()
    from matplotlib import font_manager  # noqa: PLC0415

    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((family for family in FONT_FAMILIES if family in installed), FONT_FAMILIES[-1])


@contextmanager
def compact_style() -> Iterator[None]:
    """``COMPACT_RC`` and the font family, for the figures drawn (and saved) inside the block."""
    plt = pyplot()
    with plt.rc_context({**COMPACT_RC, "font.family": font_family()}):
        yield


def clean(ax: Any) -> None:
    """The axes on the surface colour, muted ticks without marks and no frame."""
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def frame(ax: Any) -> None:
    """A map's axes: no ticks, a thin frame in the axis colour."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.6)


def halo() -> list[Any]:
    """The white outline that keeps text over a map readable (matplotlib path effects)."""
    pyplot()
    from matplotlib import patheffects  # noqa: PLC0415

    return [patheffects.withStroke(linewidth=2.2, foreground="white")]


def style_axes(ax: Any, grid_axis: str = "both") -> None:
    """A chart's axes: no top and right spines, a light grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def map_panel(ax: Any, rgb: Any, extent: tuple[float, float, float, float], letter: str, title: str) -> None:
    """An RGB map image in a framed panel titled ``<letter>   <title>``."""
    ax.imshow(rgb, extent=extent, interpolation="antialiased")
    frame(ax)
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=8.5, color=INK, pad=4, fontweight="semibold")


def scale_bar(ax: Any, extent: tuple[float, float, float, float]) -> None:
    """A black and white scale bar of a round length in the lower left corner of a map panel."""
    left, right, bottom, top = extent
    length = bar_length(right - left)
    x0, y0, height = left + 0.05 * (right - left), bottom + 0.045 * (top - bottom), 0.011 * (top - bottom)
    plt = pyplot()
    for start, face in ((x0, INK), (x0 + length / 2, "white")):
        ax.add_patch(plt.Rectangle((start, y0), length / 2, height, facecolor=face, edgecolor=INK, lw=0.5,
                                   zorder=5))
    for x, text in ((x0, "0"), (x0 + length, distance_label(length))):
        ax.text(x, y0 + 1.8 * height, text, ha="center", va="bottom", fontsize=6.5, color=INK,
                path_effects=halo(), zorder=6)


def north_arrow(ax: Any) -> None:
    """An arrow and N in the upper right corner of a map panel."""
    ax.annotate("", xy=(0.93, 0.93), xytext=(0.93, 0.83), xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>,head_width=0.25,head_length=0.5", "color": INK, "lw": 0.9})
    ax.text(0.93, 0.945, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
            fontweight="semibold", color=INK, path_effects=halo())


def swatch(colour: Any, label: str) -> Any:
    """A legend entry: a patch of ``colour`` with a thin outline."""
    pyplot()
    from matplotlib.patches import Patch  # noqa: PLC0415

    return Patch(facecolor=colour, edgecolor=AXIS, linewidth=0.4, label=label)


def bottom_legends(fig: Any, axes: Any, left: list[Any], left_title: str, right: list[Any], right_title: str) -> None:
    """One legend under each column of a 2 x 2 map figure."""
    for handles, title, box in ((left, left_title, axes[1, 0].get_position()),
                                (right, right_title, axes[1, 1].get_position())):
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(box.x0, box.y0 - 0.012), ncol=1,
                   title=title, title_fontsize=8.5, fontsize=8.5, alignment="left", borderaxespad=0.0,
                   handleheight=1.0)


def bar_length(span: float) -> float:
    """A scale-bar length: 1, 2 or 5 times a power of ten metres, the longest within a quarter of ``span`` metres."""
    limit = span / 4
    power = 10.0 ** math.floor(math.log10(limit))
    return max(step * power for step in (1, 2, 5) if step * power <= limit)


def distance_label(metres: float) -> str:
    """``1000`` -> ``"1 km"``, ``500`` -> ``"500 m"``."""
    return f"{metres / 1000:g} km" if metres >= 1000 else f"{metres:g} m"


def save(fig: Any, path: str | Path, command: str, dpi: int = FIGURE_DPI) -> Path:
    """Write ``fig`` to ``path`` as a PNG at ``dpi`` (``FIGURE_DPI``), close it and return the path.

    ``command`` is the command that drew the figure (``sfe evaluate structure``,
    ``sfe figures curve``); it goes into the PNG metadata as ``Source``. The
    image is written through ``<name>.part`` (in the format of ``path``'s
    suffix, PNG without one), so a run killed while drawing leaves no half image.
    """
    from .. import __version__  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part, part.open("wb") as part_file:
        fig.savefig(
            part_file, format=path.suffix.lstrip(".").lower() or "png", dpi=dpi, bbox_inches="tight",
            metadata={"Software": f"structure-from-embeddings {__version__}", "Source": command},
        )
    pyplot().close(fig)
    return path


__all__ = [
    "COMPACT_RC",
    "FIGURE_DPI",
    "FONT_FAMILIES",
    "bar_length",
    "bottom_legends",
    "clean",
    "compact_style",
    "distance_label",
    "font_family",
    "frame",
    "halo",
    "map_panel",
    "north_arrow",
    "pyplot",
    "save",
    "scale_bar",
    "style_axes",
    "swatch",
]
