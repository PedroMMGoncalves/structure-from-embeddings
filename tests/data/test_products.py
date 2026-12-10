"""Issue #93: the kept products of a landscape are stored small and read back as they were made."""

from __future__ import annotations

import io
import zipfile

import numpy as np

from structure_from_embeddings.data.products import pack_arrays, unpack_arrays


def test_the_kept_arrays_are_stored_small_and_read_back_as_given() -> None:
    """``pack_arrays`` keeps each array in the smallest exact type with its bytes shuffled; floats that are
    not whole numbers, and strings, stay as they are."""
    arrays = {"counts": np.array([[0, 3], [70_000, 5]], np.uint64), "steps": np.arange(10, dtype=np.int64),
              "sums": np.array([1.0, 2.0, 3e9]), "times": np.array([4.35e8 + 0.25, np.nan]),
              "names": np.array(["red", "nir"]), "negative": np.array([-3, 4], np.int64)}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **pack_arrays(arrays))
    buffer.seek(0)
    with np.load(buffer) as stored:
        assert stored["counts"].dtype == np.uint8 and stored["steps"].dtype == np.uint8  # shuffled bytes
        back = unpack_arrays(stored)
    for name, values in arrays.items():
        assert back[name].dtype == values.dtype and back[name].shape == values.shape, name
        assert np.array_equal(back[name], values, equal_nan=values.dtype.kind == "f"), name


def test_the_bytes_of_a_kept_array_are_shuffled_on_disk() -> None:
    """The first bytes of all the values are written before the second bytes, ..., in the file itself (an
    array written in Fortran order would put them back in the order of the values)."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **pack_arrays({"counts": np.arange(1000, 1600, dtype=np.int64)}))
    with zipfile.ZipFile(buffer) as archive, archive.open("counts.npy") as member:
        version = np.lib.format.read_magic(member)
        header = np.lib.format.read_array_header_1_0(member) if version == (1, 0) else None
        assert header == ((2, 600), False, np.uint8)
        assert member.read(600) == (np.arange(1000, 1600) % 256).astype(np.uint8).tobytes()


def test_products_that_do_not_read_back_as_made_are_not_kept(tmp_path, monkeypatch) -> None:
    """Review M1: the products are read back before they replace those on disk; when the extraction read back
    is not the one in memory (a storage defect), the build stops with a data error and the earlier products
    stay as they were."""
    import pytest

    from structure_from_embeddings.base.errors import DataError
    from structure_from_embeddings.data import products
    from structure_from_embeddings.lidar.extract import (
        Extraction,
        PixelProducts,
        add_height_points,
        flags_of,
    )

    extraction = Extraction(4, 4)
    add_height_points(extraction, np.array([0, 5, 5]), np.array([0.2, 3.0, 9.0]),
                      flags_of(np.array([1, 1, 2]), np.array([1, 2, 2])), np.array([0, 2, 2]), np.array([9, 8, 7]))
    extraction.add_kept(np.array([0, 5, 5]), first=np.array([True, True, False]), return_number=np.array([1, 1, 2]),
                        number_of_returns=np.array([1, 2, 2]), scan=None, source=None, gps=None, attributes={})
    pixels = PixelProducts(20, 20)
    products.save_products(tmp_path, extraction, pixels, left=1000.0, top=5000.0, crs="EPSG:3763", survey={})
    before = products.points_path(tmp_path).read_bytes()
    unpack = products.unpack_arrays

    def damaged(stored):
        arrays = unpack(stored)
        if "hist_count" in arrays:
            arrays["hist_count"] = arrays["hist_count"] + 1
        return arrays

    monkeypatch.setattr(products, "unpack_arrays", damaged)
    extraction.add_kept(np.array([3]), first=np.array([True]), return_number=np.array([1]),
                        number_of_returns=np.array([1]), scan=None, source=None, gps=None, attributes={})
    with pytest.raises(DataError, match="do not read back"):
        products.save_products(tmp_path, extraction, pixels, left=1000.0, top=5000.0, crs="EPSG:3763", survey={})
    assert products.points_path(tmp_path).read_bytes() == before
