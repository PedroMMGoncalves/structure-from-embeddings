import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .helpers import plain

NO_GPU = {"torch": None, "cuda": False, "gpu": None, "memory_gb": None}


def test_config_init_and_show_redacts_password(tmp_path: Path, monkeypatch) -> None:
    user = tmp_path / "user"
    monkeypatch.setenv("SFE_CONFIG_DIR", str(user))
    runner = CliRunner()
    result = runner.invoke(app, ["config", "init", "--project-root", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    credentials = user / "credentials.toml"
    assert credentials.is_file()
    credentials.write_text(
        '[dgt]\nusername = "cdd-user"\npassword = "super-secret"\n', encoding="utf-8"
    )

    shown = runner.invoke(app, ["config", "show", "--project-root", str(tmp_path)])
    assert shown.exit_code == 0, shown.stdout
    assert "super-secret" not in shown.stdout
    assert "cdd-user" in shown.stdout
    assert "environment" not in shown.stdout


def test_config_show_reports_an_unreadable_settings_file_with_exit_2(tmp_path: Path, monkeypatch) -> None:
    local = tmp_path / "config" / "local"
    local.mkdir(parents=True)
    (local / "settings.toml").write_text("not toml [", encoding="utf-8")
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    result = CliRunner().invoke(app, ["config", "show", "--project-root", str(tmp_path)])
    assert result.exit_code == 2, result.output  # a traceback and exit 1 before the grouped CLI
    assert "could not read" in result.output


# ------------------------------------------------------------------ config set and config check (tool 0.1)


@pytest.fixture
def user(tmp_path: Path, monkeypatch) -> Path:
    """A user settings folder of its own, and a check that imports no torch."""
    from structure_from_embeddings.base import machine

    folder = tmp_path / "user"
    monkeypatch.setenv("SFE_CONFIG_DIR", str(folder))
    monkeypatch.setattr(machine, "gpu_facts", lambda: dict(NO_GPU))
    return folder


def test_config_set_keeps_the_other_lines_and_makes_the_workspace(tmp_path: Path, user: Path) -> None:
    from structure_from_embeddings.base.settings import load_run_settings

    user.mkdir()
    (user / "settings.toml").write_text('# my notes\n[paths]\ndata = "D:/data"  # the panel\n\n[other]\nx = 1\n',
                                        encoding="utf-8")
    workspace = tmp_path / "work space" / "sfe"
    result = CliRunner().invoke(app, ["config", "set", "--workspace", str(workspace), "--threads", "2", "--device",
                                      "cpu", "--disk-reserve-gb", "12.5", "--keep-point-clouds",
                                      "--json-out", str(tmp_path / "set.json")])
    assert result.exit_code == 0, result.output
    text = (user / "settings.toml").read_text(encoding="utf-8")
    assert text.startswith('# my notes\n[paths]\ndata = "D:/data"  # the panel\n')
    assert f"workspace = '{workspace.resolve()}'" in text and "[other]\nx = 1" in text
    assert (workspace / "cache" / "lists").is_dir()
    saved = load_run_settings()
    assert (saved.workspace, saved.threads, saved.device, saved.disk_reserve_gb, saved.keep_point_clouds) == (
        workspace.resolve(), 2, "cpu", 12.5, True)
    again = CliRunner().invoke(app, ["config", "set", "--no-keep-point-clouds"])
    assert again.exit_code == 0 and load_run_settings().keep_point_clouds is False
    assert load_run_settings().threads == 2  # only the options given change
    assert json.loads((tmp_path / "set.json").read_text(encoding="utf-8"))["command"] == "config set"
    assert "nothing changed" in CliRunner().invoke(app, ["config", "set"]).output


def test_config_set_refuses_what_it_cannot_use(tmp_path: Path, user: Path, monkeypatch) -> None:
    from structure_from_embeddings.base import machine

    result = CliRunner().invoke(app, ["config", "set", "--device", "tpu"])
    assert result.exit_code == 2 and "--device must be one of auto, cpu, cuda" in plain(result.output)
    monkeypatch.setattr(machine, "writable", lambda folder: False)
    result = CliRunner().invoke(app, ["config", "set", "--workspace", str(tmp_path / "ws")])
    assert result.exit_code == 2 and "is not writable" in plain(result.output)
    assert not (user / "settings.toml").exists()


def test_config_check_rows_and_errors(tmp_path: Path, user: Path) -> None:
    out = tmp_path / "status.json"
    result = CliRunner().invoke(app, ["config", "check", "--json-out", str(out)])
    assert result.exit_code == 2 and "no workspace is set" in result.output  # before config set
    status = json.loads(out.read_text(encoding="utf-8"))
    assert status["status"] == "error" and {"name", "state", "value", "fix"} == set(status["items"][0])
    assert CliRunner().invoke(app, ["config", "set", "--workspace", str(tmp_path / "ws"), "--threads",
                                    "1"]).exit_code == 0
    result = CliRunner().invoke(app, ["config", "check", "--toolbox-contract", "1", "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    rows = {row["name"]: row for row in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert rows["Package"]["state"] == "ok" and rows["Workspace"]["state"] == "ok"
    assert rows["torch"]["state"] == "warning" and rows["Device"]["value"] == "auto: cpu"
    assert rows["Default model family"]["value"] == "auto will pick hgb (no CUDA GPU)"
    assert rows["Threads"]["state"] == "ok" and {f"Extra {e}" for e in ("geo", "nn", "tabm")} <= set(rows)
    for extra in ("xgboost", "lightgbm", "tabm"):  # tool 0.1's rows of the model families (B8), as installed here
        installed = importlib.util.find_spec(extra) is not None
        assert rows[f"Extra {extra}"]["state"] == ("ok" if installed else "warning")
        assert rows[f"Extra {extra}"]["fix"] == ("" if installed else f'pip install "structure-from-embeddings[{extra}]"')
    result = CliRunner().invoke(app, ["config", "check", "--toolbox-contract", "2"])
    assert result.exit_code == 2
    assert "has toolbox contract 1; this toolbox needs 2: install the matching release" in plain(result.output)


class _Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - the http.server name
        self.send_response(503 if "busy" in self.path else 200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args: object) -> None:
        return


def test_config_check_online_makes_one_request_per_source(tmp_path: Path, user: Path, monkeypatch) -> None:
    from structure_from_embeddings.catalog import reach

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert reach.reach(base + "/ok")[0] == "ok"
        assert reach.reach(base + "/busy") == ("warning", "answered HTTP 503")
    finally:
        server.shutdown()
        server.server_close()
    closed = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answer)
    port = closed.server_address[1]
    closed.server_close()  # nothing listens there any more
    state, text = reach.reach(f"http://127.0.0.1:{port}/", timeout=2)
    assert state == "warning" and text.startswith("unreachable (")
    monkeypatch.setattr(reach, "embedding_endpoints", lambda: [("AlphaEarth", f"http://127.0.0.1:{port}/"),
                                                               ("TESSERA", None)])
    monkeypatch.setattr(reach, "provider_endpoints", lambda providers: [  # no request to a real provider
        ("pt-dgt", f"http://127.0.0.1:{port}/search"), ("es-x", None)])
    CliRunner().invoke(app, ["config", "set", "--workspace", str(tmp_path / "ws"), "--threads", "1"])
    out = tmp_path / "status.json"
    result = CliRunner().invoke(app, ["config", "check", "--online", "--json-out", str(out)])
    assert result.exit_code == 0, result.output  # an unreachable source warns
    rows = {row["name"]: row for row in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert rows["Reach AlphaEarth"]["state"] == "warning" and "proxy" in rows["Reach AlphaEarth"]["fix"]
    assert rows["Reach TESSERA"]["value"] == "its reader is not installed: not tried"
    assert rows["Reach es-x"]["value"] == "its index names nothing to ask for: not tried"
    assert [name for name in rows if name.startswith("Reach ")] == ["Reach AlphaEarth", "Reach TESSERA",
                                                                      "Reach pt-dgt", "Reach es-x"]
    assert rows["Reach pt-dgt"]["state"] == "warning"  # nothing listens on that port


def test_the_embedding_sources_are_named_without_a_request() -> None:
    from structure_from_embeddings.catalog.reach import embedding_endpoints

    found = dict(embedding_endpoints())
    assert set(found) == {"AlphaEarth", "TESSERA"}
    assert found["AlphaEarth"].startswith("https://storage.googleapis.com/storage/v1/b/alphaearth_foundations/o?")


def test_the_settings_tool_command_lines_run_end_to_end(tmp_path: Path, user: Path, monkeypatch) -> None:
    """T1: the argument lists of toolbox tool 0.1 run through the command line and write the list caches."""
    import importlib.util

    shell = Path(__file__).resolve().parents[2] / "shells" / "arcgis" / "sfe_tools"
    spec = importlib.util.spec_from_file_location("sfe_tools_settings_round_trip", shell / "__init__.py",
                                                  submodule_search_locations=[str(shell)])
    tools = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tools)
    spec.loader.exec_module(tools)
    workspace = tmp_path / "my workspace"
    values = {"workspace": str(workspace), "threads": 1, "device": "auto", "disk_reserve": 0.5,
              "keep_point_clouds": False, "test_connections": False}
    for argv in tools.calls("0.1", values):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    years = tools.list_cache(str(workspace), "years")
    assert years is not None and years[0] == list(range(2017, 2026)) and years[1] < 1
    status = tools.list_cache(str(workspace), "status")
    assert status is not None and any(row["name"] == "Workspace" for row in status[0])
    providers = tools.list_cache(str(workspace), "providers")
    assert providers is not None and "pt-dgt" in tools.dialog_facts("1.3", str(workspace))["providers"]
    assert tools.dialog_values("3.3", {"workspace": str(workspace)})[1]["year"][-1] == 2025
    models = tools.list_cache(str(workspace), "models")
    assert models is not None and [item["id"] for item in models[0] if item["kind"] == "family"][:3] == [
        "ridge", "rf", "hgb"]
    assert tools.dialog_values("2.1", {"workspace": str(workspace)})[1]["family"][0] == "auto"
    assert tools.byproducts("0.1", values) == [] and not tools.list_cache(str(workspace), "landscapes")
    # once 1.4 has made the workspace registry, 0.1 refreshes the landscape list of 2.1, as a by-product
    registry = workspace / "landscapes.yaml"
    registry.write_text("landscapes:\n  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n", encoding="utf-8")
    calls = tools.calls("0.1", values)
    assert len(calls) == 6 and calls[-1] == tools.calls("1.4", {"workspace": str(workspace), "aoi": "a.gpkg"})[-1]
    assert tools.byproducts("0.1", values) == [tools.LANDSCAPES_MISSED.format(registry=str(registry))]
    result = CliRunner().invoke(app, calls[-1])
    assert result.exit_code == 0, result.output
    landscapes = tools.list_cache(str(workspace), "landscapes")
    assert landscapes is not None and [(item["name"], item["built"]) for item in landscapes[0]] == [("north", False)]
    registry.write_text("landscapes: [not, a, mapping]\n", encoding="utf-8")  # the runner keeps 0.1 done
    assert CliRunner().invoke(app, calls[-1]).exit_code == 2 and len(tools.byproducts("0.1", values)) == 1
