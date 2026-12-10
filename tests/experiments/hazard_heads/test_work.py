"""The memory guard, the claims and the worker loop, with a fake free memory and a fake fit."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from structure_from_embeddings.experiments.hazard_heads.variants import Catalogue, load_catalogue
from structure_from_embeddings.experiments.hazard_heads.work import (
    AFTER_MEMORY_ERROR_SECONDS,
    POLL_SECONDS,
    STOP_FILE,
    claim,
    fit_named,
    release,
    run_confirm,
    run_transfer,
    run_worker,
    wait_for_memory,
)

from .synthetic import VARIANTS


def _catalogue(tmp_path: Path) -> Catalogue:
    path = tmp_path / "variants.yaml"
    path.write_text(VARIANTS.replace("  mlp: {kind: mlp}", "  mlp: {kind: mlp, gb: 30}\n  later: {kind: derived}\n"
                                     "  needy: {fits: [height], needs: [b_traj.npy]}"), encoding="utf-8")
    return load_catalogue(path)


def _free(values: list[float | None]) -> Iterator[float | None]:
    yield from values
    while True:
        yield values[-1]


class Recorder:
    """A fake fit that writes the predictions file, and a fake sleep."""

    def __init__(self, fail: dict[str, BaseException] | None = None) -> None:
        self.fitted: list[str] = []
        self.slept: list[float] = []
        self.fail = fail or {}

    def fit(self, work: Path, name: str, catalogue: Catalogue, log: object) -> Path:
        if name in self.fail:
            raise self.fail[name]
        self.fitted.append(name)
        path = work / f"hat_{name}.parquet"
        path.write_bytes(b"")
        return path

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


def test_the_guard_waits_for_memory_and_reports_the_wait() -> None:
    free = _free([10.0, 12.0, 20.0])
    slept: list[float] = []
    lines: list[str] = []
    assert wait_for_memory(18.0, free=lambda: next(free), sleep=slept.append, stop=lambda: False, log=lines.append,
                           label="v")
    assert slept == [POLL_SECONDS, POLL_SECONDS]
    assert lines == ["v: waiting for 18 GB free, 10.0 now"]  # once every 30 checks
    assert wait_for_memory(1.0, free=lambda: None, sleep=slept.append, stop=lambda: False, log=lines.append)
    assert not wait_for_memory(99.0, free=lambda: 1.0, sleep=slept.append, stop=lambda: True, log=lines.append)


def test_a_claim_is_held_by_one_process(tmp_path: Path) -> None:
    assert claim(tmp_path, "v")
    assert not claim(tmp_path, "v")
    release(tmp_path, "v")
    assert claim(tmp_path, "v")


def test_the_worker_fits_in_order_what_nobody_fitted_or_claimed(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    (tmp_path / "hat_quick.parquet").write_bytes(b"")  # fitted earlier
    claim(tmp_path, "quick_low")  # held by another worker
    free = _free([13.0, 40.0])  # the first variant waits once for 14 + 4 GiB
    rec = Recorder()
    done = run_worker(tmp_path, catalogue, fit=rec.fit, free=lambda: next(free), sleep=rec.sleep, log=lambda _: None)
    # derived and needy (its b_traj.npy is missing) are left; mlp needs 30 + 4 GiB, which is free
    assert done == rec.fitted == ["quick_context", "quick_four", "mlp"]
    assert rec.slept == [POLL_SECONDS]
    assert all((tmp_path / "claims" / name).is_dir() for name in done)


def test_a_fit_without_the_memory_never_starts_and_a_stop_gives_the_claim_back(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    rec = Recorder()

    def sleep(seconds: float) -> None:
        rec.sleep(seconds)
        if len(rec.slept) == 3:
            (tmp_path / STOP_FILE).write_text("", encoding="utf-8")

    done = run_worker(tmp_path, catalogue, fit=rec.fit, free=lambda: 17.9, sleep=sleep, log=lambda _: None)
    assert done == rec.fitted == []
    assert rec.slept == [POLL_SECONDS] * 3
    assert not (tmp_path / "claims" / "quick").exists()
    assert run_worker(tmp_path, catalogue, fit=rec.fit, free=lambda: 99.0, sleep=sleep, log=lambda _: None) == []


def test_a_memory_error_releases_the_claim_and_the_worker_goes_on(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    rec = Recorder(fail={"quick": MemoryError()})
    lines: list[str] = []
    done = run_worker(tmp_path, catalogue, fit=rec.fit, free=lambda: 99.0, sleep=rec.sleep, log=lines.append)
    assert not (tmp_path / "claims" / "quick").exists()  # a later pass takes it again
    assert "quick: out of memory, claim released" in lines
    assert rec.slept == [AFTER_MEMORY_ERROR_SECONDS]
    assert done == ["quick_context", "quick_low", "quick_four", "mlp"]


def test_another_error_keeps_the_claim_and_stops_the_worker(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    rec = Recorder(fail={"quick": RuntimeError("broken")})
    with pytest.raises(RuntimeError, match="broken"):
        run_worker(tmp_path, catalogue, fit=rec.fit, free=lambda: 99.0, sleep=rec.sleep, log=lambda _: None)
    assert (tmp_path / "claims" / "quick").is_dir()
    assert rec.fitted == []


def test_the_confirmation_fits_what_is_missing(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    fitted: list[str] = []

    def fit(work: Path, name: str, catalogue: Catalogue, log: object) -> Path:
        fitted.append(name)
        path = work / f"confirm_{name}.parquet"
        path.write_bytes(b"")
        return path

    assert run_confirm(tmp_path, catalogue, fit=fit, free=lambda: 99.0, log=lambda _: None) == ["c_quick"]
    assert run_confirm(tmp_path, catalogue, fit=fit, free=lambda: 99.0, log=lambda _: None) == []
    assert fitted == ["c_quick"]


def test_a_fit_by_name_waits_for_its_memory_and_a_stop_ends_the_wait(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    free = _free([20.0, 33.9, 34.0])  # mlp needs 30 + 4 GiB
    rec = Recorder()
    path = fit_named(tmp_path, "mlp", catalogue, fit=rec.fit, free=lambda: next(free), sleep=rec.sleep,
                     log=lambda _: None)
    assert path == tmp_path / "hat_mlp.parquet" and rec.slept == [POLL_SECONDS, POLL_SECONDS]
    (tmp_path / STOP_FILE).write_text("", encoding="utf-8")
    lines: list[str] = []
    assert fit_named(tmp_path, "quick", catalogue, fit=rec.fit, free=lambda: 1.0, sleep=rec.sleep,
                     log=lines.append) is None
    assert rec.fitted == ["mlp"] and lines[-1] == f"quick: {STOP_FILE} found, not fitted"


def test_the_transfer_runs_wait_for_memory_and_fit_what_is_missing(tmp_path: Path) -> None:
    catalogue = _catalogue(tmp_path)
    (tmp_path / "transfer_x_nav.parquet").write_bytes(b"")
    fitted: list[str] = []

    def fit(work: Path, name: str, catalogue: Catalogue, log: object) -> Path:
        fitted.append(name)
        return work / name

    assert run_transfer(tmp_path, catalogue, fit=fit, free=lambda: 99.0, log=lambda _: None) == [
        "x_quick", "x_nav_diagnostic"]
