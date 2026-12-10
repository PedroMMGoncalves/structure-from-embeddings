from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_ci_matrix_lints_and_runs_the_unit_tests() -> None:
    data = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    test = data["jobs"]["test"]
    matrix = test["strategy"]["matrix"]
    assert set(matrix["os"]) == {"ubuntu-latest", "windows-latest"}
    assert {"3.11", "3.12"} <= set(matrix["python-version"])
    runs = "\n".join(str(step.get("run", "")) for step in test["steps"])
    assert 'pytest -q -m "not integration"' in runs
    assert "ruff check" in runs
    assert "mypy" in runs
    # the build test needs rasterio and laspy; without these extras it is silently skipped. `all` installs every
    # optional reader (geotessera from Python 3.12, by its marker), so that a broken extra fails the job
    assert '".[dev,all]"' in runs
    assert "ruff check src tests scripts" in runs
    assert "--cov=structure_from_embeddings" in runs and "--cov-fail-under=" in runs
    python = next(step for step in test["steps"] if str(step.get("uses", "")).startswith("actions/setup-python"))
    assert python["with"]["cache"] == "pip"


def _environments(node: object) -> list[dict]:
    """Every ``env`` mapping of a workflow: of the workflow, its jobs and their steps."""
    if isinstance(node, dict):
        found = [node["env"]] if isinstance(node.get("env"), dict) else []
        return found + [env for value in node.values() for env in _environments(value)]
    if isinstance(node, list):
        return [env for value in node for env in _environments(value)]
    return []


def test_the_workflow_holds_no_secret_and_never_runs_the_live_tests() -> None:
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert "secrets." not in text, path
        assert not any("SFE_RUN_LIVE" in env for env in _environments(yaml.safe_load(text))), path


def test_no_workflow_refers_to_removed_code() -> None:
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert "benchmarks" not in text, path
