"""`sfe map train-update` and `sfe map update`: the update model and a LiDAR map brought to a later year."""

from __future__ import annotations

from pathlib import Path

import typer

from ..base.errors import ConfigError, DataError
from ..data.landscapes import choose, load_registry
from ..data.tables import refuse_other_cell_size
from .common import (
    DATA_ROOT_OPTION,
    JSON_OUT_OPTION,
    REGISTRY_OPTION,
    RESTART_OPTION,
    cap,
    default_data_root,
    default_of,
    finish_command,
    product_manifest,
    replay_finished,
)
from .groups import map_app


def _years(count: int) -> str:
    """``1 year``, ``7 years``: the summary of 3.6 read "(1 years)" (toolbox trial)."""
    return f"{count} year" if count == 1 else f"{count} years"


@map_app.command("train-update")
def train_update_command(
    output: Path = typer.Option(..., "--output", help="model file to write, e.g. models/update.joblib"),
    suffix: str = typer.Option(..., "--pair-suffix", help="old flight of X is named X<suffix>, e.g. _2017"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    model: str = typer.Option("trees", "--model", help="ridge, trees, mlp or net"),
    max_train_cells: int = typer.Option(6000, "--max-train-cells", help="cells per pair; 0 for all"),
    test: str = typer.Option(
        "none", "--test",
        help="unseen: also test the model, each pair predicted by a model trained on the pairs outside its "
             "cluster of nearby pairs and more than 500 m away, and keep the test in the model file; none: no test",
    ),
    cluster_km: float = typer.Option(
        5.0, "--cluster-km",
        help="with --test unseen: pairs whose boxes lie closer than this (km) form a cluster, tested together; "
             "0: each pair alone",
    ),
) -> None:
    """Train the map-update model on landscapes flown twice, for `sfe map update`.

    With --test unseen the model file also holds its unseen-pair test: the
    RMSE, R2 and bias of cover, height and shrub layer on each pair left out
    in turn, beside those of the old map left unchanged. Every map made with
    the model carries the test, or says that there is none. The test needs 3
    pairs in more than one cluster; otherwise the model is saved untested,
    with the reason, which the maps made with it give.
    """
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..data.pairs import flight_intervals, load_pairs
    from ..maps.update import (
        save_update_model,
        train_update_model,
        unseen_pair_test,
        update_test_lines,
    )

    if test not in ("unseen", "none"):
        raise ConfigError(f"--test must be unseen or none, not {test!r}")
    arguments = {
        "output": output, "pair_suffix": suffix, "registry": registry, "data_root": data_root, "model": model,
        "max_train_cells": max_train_cells, "test": test, "cluster_km": cluster_km,
    }
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    reg = load_registry(registry)
    parameters: dict[str, object] = {}  # with a test: its clusters, read when the manifest is written
    with open_run(
        product_manifest(output),
        command="map train-update",
        config={"pair_suffix": suffix, "model": model, "max_train_cells": cap(max_train_cells),
                **({"test": test} if test != "none" else {})},
        arguments=arguments,
        seeds={"training_sample": default_of(train_update_model, "seed")},
        routing={"model": model},
        parameters=parameters,
    ) as run:
        tables = load_pairs(reg, data_root, suffix)
        intervals = flight_intervals(reg, tables, suffix)
        trained = train_update_model(tables, kind=model, max_train_cells=cap(max_train_cells),
                                     intervals=intervals, log=typer.echo)
        record, reason = None, None
        if test == "unseen":
            names = [str(table["landscape"].iloc[0]) for table in tables]
            try:
                record = unseen_pair_test(tables, [reg[name] for name in names], kind=model,
                                          max_train_cells=cap(max_train_cells), intervals=intervals,
                                          cluster_km=cluster_km,
                                          progress=lambda done, total, text: current().progress("update test", done,
                                                                                              total, text))
            except DataError as exc:  # too few pairs, one cluster, or none testable: saved untested, with the reason
                reason = str(exc)
                run.warn(reason)
                typer.echo(f"warning: {reason}")
        if record is not None:  # without a test: the warning above, or nothing when none was asked for
            parameters.update({key: record[key] for key in ("cluster_km", "clusters")})
            for line in update_test_lines(record):
                typer.echo(line)
        path = save_update_model(trained, output, test=record, untested_reason=reason)
        run.add_output("model", path)
    typer.echo(f"wrote {path}")


@map_app.command("update")
def update_map_command(
    name: str = typer.Argument(..., help="landscape flown once, built with `sfe data build`"),
    year: int = typer.Option(..., "--year", help="year to map; not before the survey"),
    model_file: Path = typer.Option(..., "--model-file", help="model written by `sfe map train-update`"),
    output: Path = typer.Option(..., "--output", help="GeoTIFF to write"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    json_out: Path | None = JSON_OUT_OPTION,
    force: bool = RESTART_OPTION,
) -> None:
    """Bring a landscape's LiDAR map forward to a later year with that year's embeddings.

    Any built landscape can be updated, in any CRS: the update model (`sfe
    map train-update`, trained on landscapes flown twice) takes its LiDAR
    structure and its embeddings of the LiDAR year and of --year. The map is a
    GeoTIFF of cover, height and shrub layer on the landscape's grid. Its
    sidecar records the update model's pairs and their intervals, whether this
    interval is an extrapolation of theirs, the model's unseen-pair test (or
    that it has none) and the limits of the map, which the GeoTIFF tags
    repeat. A prediction, not validated at the location. With --run-dir, an
    update that finished with the same values is kept, not made again.
    """
    import json

    from ..base.runs import open_run
    from ..maps.update import (
        load_update_record,
        untested_update,
        update_landscape,
        update_test_lines,
    )

    arguments = {
        "name": name, "year": year, "model_file": model_file, "output": output, "registry": registry,
        "data_root": data_root, "json_out": json_out,
    }
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    landscape = choose(load_registry(registry), [name])[0]
    table = landscape.table_path(data_root)
    if replay_finished("map update", arguments, json_out, force=force,
                       inputs={"model_file": model_file, "table": table}):
        return
    with open_run(
        product_manifest(output),
        command="map update",
        config={"landscape": landscape.name, "year": year, "model_file": str(model_file)},
        arguments=arguments,
    ) as run:
        trained, test, reason = load_update_record(model_file)
        written = update_landscape(trained, landscape, data_root, year, output, test=test,
                                   model_file=str(model_file), log=typer.echo, untested_reason=reason)
        run.add_input("model_file", model_file)
        run.add_input("table", table)
        sidecar = json.loads(written.with_suffix(".json").read_text(encoding="utf-8"))
        warnings = list(sidecar["warnings"])
        if sidecar["extrapolation"]:
            warnings.append(f"{_years(sidecar['years_since_survey'])} after the LiDAR is outside the intervals of the "
                            f"update model's pairs ({', '.join(map(str, sidecar['training_intervals_years']))} "
                            "years): an extrapolation")
        if test is None:
            warnings.append(untested_update(reason))
        for text in warnings:
            run.warn(text)
        outputs = {key: path for key, path in (("map", written), ("sidecar", written.with_suffix(".json")))
                   if path.is_file()}
        for key, path in outputs.items():
            run.add_output(key, path)
    intervals = ", ".join(map(str, trained.intervals)) or "not recorded"
    summary = [
        f"{landscape.name}: the LiDAR map of {landscape.year} updated to {year} ({_years(year - landscape.year)}), "
        f"grid {landscape.crs}",
        f"{trained.kind} update model {model_file.name}: {len(trained.pairs)} landscapes flown twice, "
        f"{intervals} years apart",
        f"{sidecar['cells_predicted']} of {sidecar['cells_in_survey']} cells of the survey mapped",
        update_test_lines(test, reason)[0],
        f"wrote {written}",
    ]
    for text in warnings:
        typer.echo(f"warning: {text}")
    finish_command("map update", json_out, outputs=outputs, summary=summary, warnings=warnings,
                   limits=sidecar["limits"], test=sidecar["test"])
