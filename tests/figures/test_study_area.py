import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.figures.study_area import (
    Highlight,
    PlaceLabel,
    centres,
    study_area_figure,
)

pytest.importorskip("matplotlib")
pytest.importorskip("rasterio")

PANEL = [Landscape("north", "North", 2024, (-8.13, 40.55, -8.10, 40.57)),
         Landscape("south", "South", 2024, (-6.95, 40.54, -6.92, 40.56))]
PAIRS = [Landscape("u1", "Pair 1", 2019, (-1.78, 42.80, -1.76, 42.81))]


def test_centres_are_in_laea_metres() -> None:
    xs, ys = centres(PANEL)
    assert 2.6e6 < xs[0] < xs[1] < 3.0e6 and 1.8e6 < ys[0] < 2.2e6


def test_study_area_with_highlights_labels_and_a_basemap(tmp_path) -> None:
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    basemap = tmp_path / "ne_countries.gpkg"
    gpd.GeoDataFrame({"ADMIN": ["Iberia", "Far away"]},
                     geometry=[box(-10, 36, 3, 44), box(100, 0, 101, 1)], crs=4326).to_file(basemap)
    path = study_area_figure(
        {"Space: {n} landscapes": PANEL, "Time: {n} pairs": PAIRS}, tmp_path / "area.png",
        highlights=[Highlight("north", "North", 40.0, 40.0, "left"), Highlight("u1", "Pair 1", 0.0, -80.0, "center")],
        labels=[PlaceLabel("SPAIN", -4.0, 40.5)], frame_box=(-10.0, 36.0, 3.6, 44.2), basemap=basemap,
        command="sfe figures study-area",
    )
    assert path.stat().st_size > 20_000
    plain = study_area_figure({"Panel": PANEL}, tmp_path / "plain.png", highlights=[], labels=[], frame_box=None,
                              basemap=None, command="sfe figures study-area")
    assert plain.is_file()


def test_study_area_refuses_an_unknown_highlight_and_a_fifth_group(tmp_path) -> None:
    with pytest.raises(ConfigError, match="--highlight west is in no --group"):
        study_area_figure({"Panel": PANEL}, tmp_path / "x.png", highlights=[Highlight("west", "W", 0, 0, "left")],
                          labels=[], frame_box=None, basemap=None, command="sfe figures study-area")
    with pytest.raises(ConfigError, match="1 to 4 groups"):
        study_area_figure({str(k): PANEL for k in range(5)}, tmp_path / "x.png", highlights=[], labels=[],
                          frame_box=None, basemap=None, command="sfe figures study-area")
    assert not (tmp_path / "x.png").exists()
