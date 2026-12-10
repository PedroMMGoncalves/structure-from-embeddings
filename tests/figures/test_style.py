import pytest

from structure_from_embeddings import __version__
from structure_from_embeddings.base import palette
from structure_from_embeddings.figures.style import FIGURE_DPI, pyplot, save

pytest.importorskip("matplotlib")


def test_save_writes_a_png_at_the_package_resolution_with_its_source(tmp_path) -> None:
    from PIL import Image

    plt = pyplot()
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1], color=palette.SERIES[0])
    path = save(fig, tmp_path / "new" / "line.png", "sfe figures curve")
    assert path == tmp_path / "new" / "line.png" and not plt.fignum_exists(fig.number)  # written and closed
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert round(image.info["dpi"][0]) == FIGURE_DPI == 300
        assert image.info["Software"] == f"structure-from-embeddings {__version__}"
        assert image.info["Source"] == "sfe figures curve"


def test_compact_style_applies_inside_the_block_only() -> None:
    from structure_from_embeddings.figures.style import (
        COMPACT_RC,
        FONT_FAMILIES,
        compact_style,
        font_family,
    )

    plt = pyplot()
    before = plt.rcParams["font.size"]
    with compact_style():
        assert plt.rcParams["font.size"] == COMPACT_RC["font.size"] == 8
        assert plt.rcParams["font.family"] == [font_family()]
    assert plt.rcParams["font.size"] == before
    assert font_family() in FONT_FAMILIES


def test_scale_bars_take_a_round_length() -> None:
    from structure_from_embeddings.figures.style import bar_length, distance_label

    assert bar_length(1_150_000) == 200_000  # the study area of the EGU 2027 figures
    assert bar_length(6_000) == 1_000 and bar_length(2_400) == 500 and bar_length(400) == 100
    assert distance_label(200_000) == "200 km" and distance_label(500) == "500 m" and distance_label(1_500) == "1.5 km"
