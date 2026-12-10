"""`sfe data add` from a box: a new name is registered, a name again and a box of three numbers are refused."""

from pathlib import Path

from typer.testing import CliRunner

from structure_from_embeddings.cli import app


def _registry(tmp_path: Path) -> Path:
    path = tmp_path / "landscapes.yaml"
    path.write_text(
        "# boxes are fixed\nlandscapes:\n  arga: {label: Serra de Arga, year: 2025, "
        "bbox: [-8.735, 41.775, -8.685, 41.820]}",
        encoding="utf-8",
    )
    return path


def test_cli_add_landscape(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    ok = CliRunner().invoke(
        app,
        ["data", "add", "lousa", "--bbox=-8.245,40.065,-8.195,40.110", "--year", "2024",
         "--label", "Serra da Lousã", "--registry", str(path)],
    )
    assert ok.exit_code == 0, ok.output
    assert "registered lousa" in ok.output
    again = CliRunner().invoke(
        app, ["data", "add", "lousa", "--bbox=-8.0,40.0,-7.9,40.1", "--year", "2024", "--registry", str(path)]
    )
    assert again.exit_code == 2
    bad = CliRunner().invoke(
        app, ["data", "add", "x", "--bbox=1,2,3", "--year", "2024", "--registry", str(path)]
    )
    assert bad.exit_code == 2
