"""Literal defaults of the CLI equal the constants and function defaults they stand for (design 6.17)."""

import inspect

import typer.main

from structure_from_embeddings.base.constants import PT_TM06
from structure_from_embeddings.catalog.dgt import TERRAIN_COLLECTIONS
from structure_from_embeddings.cli import app
from structure_from_embeddings.data.sampling import sample_landscapes
from structure_from_embeddings.experiments.hazard import space_predictions
from structure_from_embeddings.methods.stats import LANDSCAPE_BOOTSTRAP_REPS
from structure_from_embeddings.methods.validation import CLUSTER_GAP_KM


def _default(path: tuple[str, ...], option: str) -> object:
    command = typer.main.get_command(app)
    for name in path:
        command = command.commands[name]
    (parameter,) = [p for p in command.params if option in p.opts]
    return parameter.default


def _signature_default(function, name: str) -> object:
    return inspect.signature(function).parameters[name].default


def test_cli_defaults_equal_their_references() -> None:
    assert _default(("evaluate", "hazard"), "--bootstrap") == LANDSCAPE_BOOTSTRAP_REPS == 2000
    assert _default(("map", "predict"), "--crs") == PT_TM06 == "EPSG:3763"
    assert _default(("data", "download-dgt"), "--collections") == ",".join(TERRAIN_COLLECTIONS) == "MDT-2m,MDS-2m"
    cells = _signature_default(space_predictions, "max_train_cells")
    assert cells == 6000
    for path in (
        ("evaluate", "structure"),
        ("evaluate", "hazard"),
        ("evaluate", "fuels"),
        ("map", "train"),
        ("map", "predict"),
        ("map", "train-update"),
    ):
        assert _default(path, "--max-train-cells") == cells, path
    assert _default(("data", "sample"), "--seed") == _signature_default(sample_landscapes, "seed") == 2027
    for path in (("evaluate", "update"), ("evaluate", "trajectory"), ("map", "train-update")):
        assert _default(path, "--cluster-km") == CLUSTER_GAP_KM == 5.0, path
