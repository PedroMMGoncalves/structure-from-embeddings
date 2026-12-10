from types import SimpleNamespace

import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data import embeddings
from structure_from_embeddings.data.embeddings import embedding_columns, retried


def test_embedding_columns() -> None:
    table = pd.DataFrame({"ae_00": [1.0], "te_000": [2.0], "height": [3.0]})
    assert embedding_columns(table) == ["ae_00", "te_000"]


def test_remote_embedding_reads_are_retried_but_missing_data_is_not() -> None:
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 2:
            raise OSError("HTTP response code: 502")
        return "grid"

    assert retried(flaky, wait_s=0.0) == "grid" and len(calls) == 2

    def missing():
        calls.append(1)
        raise DataError("no AlphaEarth tile")

    calls.clear()
    with pytest.raises(DataError):
        retried(missing, wait_s=0.0)
    assert len(calls) == 1


@pytest.mark.parametrize("error", [ConfigError("year 2016 is outside the AlphaEarth range 2017-2025"),
                                   DataError("no AlphaEarth tile"), ImportError("No module named 'gcsfs'")])
def test_configuration_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    # an error that cannot recover is raised at once by both readers: neither waits before raising it
    waits: list[float] = []
    monkeypatch.setattr(embeddings.time, "sleep", waits.append)

    def fails(*_args: object) -> None:
        raise error

    with pytest.raises(type(error)):
        retried(fails)
    monkeypatch.setattr(embeddings, "alphaearth_grid", fails)
    landscape = SimpleNamespace(name="a", crs="EPSG:3763")
    with pytest.raises(type(error)):
        embeddings.read_year(landscape, 2016, (0.0, 0.0, 1.0, 1.0), None, 1, 1, 2, lambda _m: None)  # type: ignore[arg-type]
    assert waits == []


def test_both_readers_keep_their_waits_for_errors_that_can_recover(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(embeddings.time, "sleep", waits.append)

    def fails(*_args: object) -> None:
        raise OSError("HTTP response code: 502")

    with pytest.raises(OSError):
        retried(fails)
    assert waits == [20.0, 40.0]
    waits.clear()
    monkeypatch.setattr(embeddings, "alphaearth_grid", fails)
    logged: list[str] = []
    landscape = SimpleNamespace(name="a", crs="EPSG:3763")
    with pytest.raises(OSError):
        embeddings.read_year(landscape, 2020, (0.0, 0.0, 1.0, 1.0), None, 1, 1, 2, logged.append)  # type: ignore[arg-type]
    assert waits == [10.0, 20.0] and len(logged) == 2 and "retrying" in logged[0]
