import json

import numpy as np
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.geo.grid import box_grid
from structure_from_embeddings.maps.geotiff import BANDS, NODATA
from structure_from_embeddings.maps.predict import predict_box

rasterio = pytest.importorskip("rasterio")


BOX = (-8.10, 40.00, -8.09, 40.01)


@pytest.fixture
def fake_embeddings(data, monkeypatch):
    """Embeddings for the target box: rows drawn from the synthetic landscapes."""
    features = embedding_columns(data)
    calls: list[dict] = []

    def embedding_table(rows, cols, **kwargs):
        calls.append(kwargs)
        table = data[features].sample(len(rows), random_state=0, replace=True).reset_index(drop=True)
        table.iloc[0] = np.nan  # one cell without coverage
        return table

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    return calls


def test_predict_box_writes_a_geotiff_and_a_sidecar(
    landscapes, data_root, tmp_path, fake_embeddings
) -> None:
    output = predict_box(
        landscapes, data_root, BOX, 2023, tmp_path / "maps" / "box.tif",
        kind="ridge", log=lambda _text: None,
    )
    left, top, n_rows, n_cols = box_grid(BOX, "EPSG:3763")  # the default of predict_box
    with rasterio.open(output) as src:
        assert src.count == len(BANDS)
        assert src.descriptions == BANDS
        assert (src.height, src.width) == (n_rows, n_cols)
        assert (src.transform.c, src.transform.f, src.transform.a) == (left, top, 40.0)
        assert src.crs.to_epsg() == 3763
        cover = src.read(1)
        types = src.read(4)
    assert cover[0, 0] == NODATA  # the cell without embeddings
    valid = cover[cover != NODATA]
    assert valid.size == n_rows * n_cols - 1
    assert valid.min() >= 0.0 and valid.max() <= 1.0
    assert set(np.unique(types[types != NODATA])) <= {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert "Not validated" in sidecar["warning"]
    assert sidecar["year"] == 2023 and sidecar["model"] == "ridge"
    assert sidecar["training_landscapes"] == ["north", "centre", "south"]
    assert sidecar["cells_without_embeddings"] == 1
    assert fake_embeddings[0]["year"] == 2023 and fake_embeddings[0]["crs"] == "EPSG:3763"
    assert not output.with_suffix(".png").exists()  # the command draws the picture


def test_predict_box_can_cap_training_cells_and_needs_training_data(
    landscapes, data_root, tmp_path, fake_embeddings
) -> None:
    output = predict_box(
        landscapes, data_root, BOX, 2023, tmp_path / "capped.tif",
        kind="ridge", max_train_cells=200, log=lambda _text: None,
    )
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["training_cells"] == 600
    with pytest.raises(DataError, match="no training"):
        predict_box([], data_root, BOX, 2023, tmp_path / "none.tif")


def test_a_saved_model_gives_the_same_map_without_training(
    landscapes, data_root, tmp_path, fake_embeddings, monkeypatch
) -> None:
    import structure_from_embeddings.maps.predict as predict_module
    from structure_from_embeddings.maps.model_file import load_model, save_model, train_model

    trained = train_model(landscapes, data_root, kind="ridge", log=lambda _t: None)
    assert trained.landscapes == ("north", "centre", "south")
    assert trained.type_names()[0].startswith("1: ")
    path = save_model(trained, tmp_path / "models" / "ridge.joblib")
    loaded = load_model(path)
    assert loaded.features == trained.features and loaded.created == trained.created

    direct = predict_box(
        landscapes, data_root, BOX, 2023, tmp_path / "direct.tif", kind="ridge", log=lambda _t: None
    )

    def no_training(*_args, **_kwargs):
        raise AssertionError("a saved model must not be retrained")

    monkeypatch.setattr(predict_module, "train_model", no_training)
    reused = predict_box(
        [], data_root, BOX, 2023, tmp_path / "reused.tif", model=loaded, log=lambda _t: None
    )
    with rasterio.open(direct) as a, rasterio.open(reused) as b:
        assert np.array_equal(a.read(), b.read())
    sidecar = json.loads(reused.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["model_trained"] == trained.created
    assert sidecar["training_landscapes"] == ["north", "centre", "south"]


def test_type_raster_carries_its_colours_and_class_names(
    landscapes, data_root, tmp_path, fake_embeddings
) -> None:
    output = predict_box(
        landscapes, data_root, BOX, 2023, tmp_path / "map.tif", kind="ridge", log=lambda _t: None
    )
    types_path = tmp_path / "map_types.tif"
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["types_raster"] == "map_types.tif"
    with rasterio.open(output) as src:
        float_types = src.read(4)
    with rasterio.open(types_path) as src:
        assert src.dtypes == ("uint8",) and src.nodata == 255
        grid = src.read(1)
        colours = src.colormap(1)
        tags = src.tags(1)
    assert grid[0, 0] == 255  # the cell without embeddings
    valid = float_types != NODATA
    assert np.array_equal(grid[valid], float_types[valid].astype(np.uint8))
    assert colours[0][:3] == (220, 239, 227) and colours[255][3] == 0
    assert tags["CLASS_0"].startswith("1: ") and "cover" in tags["CLASS_0"]
    assert sidecar["structure_type_names"]["0"] == tags["CLASS_0"]


def test_sidecar_describes_the_stored_band(landscapes, data_root, tmp_path, fake_embeddings) -> None:
    # the confidence block describes the band the model file stores (a width per class of predicted value,
    # stretched by the spread), read from that band, and quotes no research number of another band
    from structure_from_embeddings.maps.model_file import train_model
    from structure_from_embeddings.methods.confidence import class_labels

    trained = train_model(landscapes, data_root, kind="ridge", confidence=2, log=lambda _t: None)
    bands = trained.bands
    output = predict_box([], data_root, BOX, 2023, tmp_path / "banded.tif", model=trained, log=lambda _t: None)
    text = output.with_suffix(".json").read_text(encoding="utf-8")
    confidence = json.loads(text)["confidence"]
    assert set(confidence) == {"level", "members", "band", "class_widths"}
    assert confidence["level"] == bands.level == 0.9 and confidence["members"] == len(bands.members) == 2
    assert "width per class of predicted value" in confidence["band"] and "spread" in confidence["band"]
    assert confidence["class_widths"] == {
        target: dict(zip(class_labels(target), (float(w) for w in bands.class_widths[target]), strict=True))
        for target in bands.targets
    }
    assert list(confidence["class_widths"]["height"]) == ["below 2 m", "2-5 m", "5-10 m", "10-20 m", "above 20 m"]
    assert list(confidence["class_widths"]["cover"]) == ["below 0.1", "0.1-0.4", "above 0.4"]
    assert "note" not in confidence and "between 49% and 99%" not in text


def test_the_bands_of_a_model_file_measure_the_buffer_in_each_landscapes_crs(landscapes, data_root,
                                                                             monkeypatch) -> None:
    # review R3: `sfe map train --confidence` passes the CRS of its landscapes to the leave-one-out fits
    from structure_from_embeddings.maps.model_file import train_model
    from structure_from_embeddings.methods import confidence

    seen: dict[str, object] = {}
    fit = confidence.fit_bands

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return fit(*args, **kwargs)

    monkeypatch.setattr(confidence, "fit_bands", spy)
    train_model(landscapes, data_root, kind="ridge", confidence=2, log=lambda _t: None)
    assert seen["crs_of"] == {ls.name: ls.crs for ls in landscapes}
