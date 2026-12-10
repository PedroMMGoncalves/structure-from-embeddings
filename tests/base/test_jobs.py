"""Run folders (T19): atomic writes, the lock, events and heartbeats, cancel, stamps and finished units."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from structure_from_embeddings.base import files, jobs, processes
from structure_from_embeddings.base.errors import Cancelled, ConfigError
from structure_from_embeddings.base.manifest import utc_now

SRC = Path(__file__).resolve().parents[2] / "src"


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def test_a_file_goes_through_part_and_a_rename(tmp_path: Path) -> None:
    target = tmp_path / "table.csv"
    files.part_path(target).write_text("left by a killed run", encoding="utf-8")
    with files.atomic_path(target) as part:
        assert part == tmp_path / "table.csv.part" and not part.exists()  # a stale part is never reused
        part.write_text("a,b\n", encoding="utf-8")
        assert not target.exists()  # nobody sees half of it
    assert target.read_text(encoding="utf-8") == "a,b\n" and not files.part_path(target).exists()
    with pytest.raises(RuntimeError), files.atomic_path(tmp_path / "other.csv") as part:
        part.write_text("half", encoding="utf-8")
        raise RuntimeError("killed")
    assert not (tmp_path / "other.csv").exists() and not (tmp_path / "other.csv.part").exists()
    files.write_json_atomic(tmp_path / "x" / "r.json", {"a": 1})
    assert files.read_json(tmp_path / "x" / "r.json") == {"a": 1}
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    assert files.read_json(tmp_path / "broken.json") is None and files.read_json(tmp_path / "none.json") is None


def test_the_lock_refuses_a_live_process_and_takes_over_a_dead_one(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "run"
    job = jobs.Job(folder).start()
    lock = json.loads((folder / jobs.LOCK_FILE).read_text(encoding="utf-8"))
    assert lock["pid"] == os.getpid() and lock["started"] == job.started
    job.close()
    assert not (folder / jobs.LOCK_FILE).exists()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (folder / jobs.LOCK_FILE).write_text(json.dumps({"pid": sleeper.pid, "started": "then"}), encoding="utf-8")
        with pytest.raises(ConfigError, match=rf"in use by process {sleeper.pid} \(started then\)"):
            jobs.Job(folder).start()
    finally:
        sleeper.kill()
        sleeper.wait()
    dead = _dead_pid()
    (folder / jobs.LOCK_FILE).write_text(json.dumps({"pid": dead, "started": "earlier"}), encoding="utf-8")
    job = jobs.Job(folder).start()
    try:
        assert json.loads((folder / jobs.LOCK_FILE).read_text(encoding="utf-8"))["pid"] == os.getpid()
        assert f"took over the lock of process {dead}" in capsys.readouterr().out
        logged = [e for e in _lines(folder / jobs.PROGRESS_FILE) if e["event"] == "log"]
        assert "no longer running" in logged[-1]["message"]
    finally:
        job.close()
    (folder / jobs.LOCK_FILE).write_text("half a lock", encoding="utf-8")  # killed while writing it
    jobs.Job(folder).start().close()


def test_processes_are_told_alive_or_gone() -> None:
    assert processes.process_alive(os.getpid())
    assert not processes.process_alive(_dead_pid()) and not processes.process_alive(0)


needs_start_times = pytest.mark.skipif(processes.process_started(os.getpid()) is None,
                                       reason="no process start times on this platform")


@needs_start_times
def test_a_lock_whose_pid_now_belongs_to_a_later_process_is_taken_over(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "run"
    folder.mkdir()
    before = time.time()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        begun = processes.process_started(sleeper.pid)
        assert begun is not None and before - 1 <= begun <= time.time() + 1
        lock = folder / jobs.LOCK_FILE
        lock.write_text(json.dumps({"pid": sleeper.pid, "started": utc_now(), "process_started": begun}),
                        encoding="utf-8")  # the lock as the sleeper itself would write it: refused
        with pytest.raises(ConfigError, match=rf"in use by process {sleeper.pid}"):
            jobs.Job(folder).start()
        # a lock taken a minute before the process with this PID started: its writer is gone, the PID reused
        taken = datetime.fromtimestamp(begun - 60, UTC).isoformat(timespec="seconds")
        lock.write_text(json.dumps({"pid": sleeper.pid, "started": taken}), encoding="utf-8")
        job = jobs.Job(folder).start()
        try:
            assert json.loads(lock.read_text(encoding="utf-8"))["pid"] == os.getpid()
            out = capsys.readouterr().out
            assert f"took over the lock of process {sleeper.pid} (started {taken})" in out
            assert f"PID {sleeper.pid} is now another process" in out
        finally:
            job.close()
        lock.write_text(json.dumps({"pid": sleeper.pid, "started": utc_now(), "process_started": begun - 30}),
                        encoding="utf-8")  # the PID of a process that started at another time
        jobs.Job(folder).start().close()
        assert "is now another process" in capsys.readouterr().out
    finally:
        sleeper.kill()
        sleeper.wait()
    job = jobs.Job(folder).start()
    try:  # the lock records the start of its own process
        record = json.loads((folder / jobs.LOCK_FILE).read_text(encoding="utf-8"))
        assert record["process_started"] == pytest.approx(processes.process_started(os.getpid()))
    finally:
        job.close()


def test_events_go_to_the_log_and_in_events_mode_to_stdout(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "run"
    job = jobs.Job(folder, events=True).start()
    job.progress("tiles", 3, 12, "tile 0003")
    job.warning("careful")
    job.output("map", tmp_path / "m.tif")
    job.close()
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith(jobs.EVENT_PREFIX)]
    events = [json.loads(line[len(jobs.EVENT_PREFIX):]) for line in printed]
    assert events[0] == {"event": "progress", "phase": "tiles", "done": 3, "total": 12, "message": "tile 0003"}
    assert [e["event"] for e in events] == ["progress", "warning", "output", "end"]
    assert "peak_memory_gb" in events[-1]
    logged = _lines(folder / jobs.PROGRESS_FILE)
    assert [e["event"] for e in logged] == ["progress", "warning", "output", "end"] and "time" in logged[0]
    quiet = jobs.Job(tmp_path / "quiet").start()  # text mode: the log only
    quiet.progress("tiles", 1, 2)
    quiet.close()
    assert jobs.EVENT_PREFIX not in capsys.readouterr().out
    assert _lines(tmp_path / "quiet" / jobs.PROGRESS_FILE)[0]["done"] == 1


def test_heartbeats_come_while_the_command_works(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(jobs, "HEARTBEAT_SECONDS", 0.15)
    monkeypatch.setattr(jobs, "CANCEL_POLL_SECONDS", 0.03)
    job = jobs.Job(tmp_path / "run", events=True).start()
    time.sleep(0.7)
    job.close()
    beats = [e for e in _lines(tmp_path / "run" / jobs.PROGRESS_FILE) if e["event"] == "heartbeat"]
    assert len(beats) >= 2 and capsys.readouterr().out.count('"heartbeat"') == len(beats)


def test_a_cancel_request_stops_the_command_at_its_next_check(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    job = jobs.Job(folder).start()
    job.check()
    (folder / jobs.CANCEL_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(Cancelled, match="run the same command again to resume") as caught:
        job.progress("tiles", 4, 12)
    assert caught.value.exit_code == 5
    job.close()
    assert not (folder / jobs.CANCEL_FILE).exists()  # consumed: a rerun starts afresh


def test_a_command_that_reaches_no_check_is_interrupted(tmp_path: Path) -> None:
    script = textwrap.dedent("""
        import sys, threading, time
        from pathlib import Path
        from structure_from_embeddings.base import jobs
        from structure_from_embeddings.base.errors import Cancelled
        jobs.CANCEL_POLL_SECONDS, jobs.CANCEL_GRACE_SECONDS = 0.05, 0.5
        folder = Path(sys.argv[1])
        job = jobs.open_job(folder)
        threading.Timer(0.3, lambda: (folder / jobs.CANCEL_FILE).write_text("{}")).start()
        started = time.monotonic()
        try:
            while time.monotonic() - started < 30:
                sum(range(1000))  # a long loop without a check
        except Cancelled:
            print(f"cancelled after {time.monotonic() - started:.1f} s")
            jobs.close_job()
            sys.exit(5)
        sys.exit(0)
    """)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path / "run")], capture_output=True, text=True,
                          env=env, timeout=60, check=False)
    assert done.returncode == 5, done.stderr
    assert float(done.stdout.split()[-2]) < 5


def test_stamps_resume_refuse_and_restart(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    output = tmp_path / "map.tif"
    job = jobs.Job(folder).start()
    try:
        job.resume("map predict", {"year": 2024, "aoi": tmp_path / "a.gpkg"})
        request = files.read_json(folder / jobs.REQUEST_FILE)
        assert request["commands"]["map predict"]["stamps"] == {"year": 2024, "aoi": str(tmp_path / "a.gpkg")}
        assert job.finished("map predict", "result") is None
        output.write_bytes(b"pixels")
        job.finish("map predict", "result", [output], {"summary": ["wrote it"]})
        assert job.finished("map predict", "result")["result"] == {"summary": ["wrote it"]}
        job.resume("map predict", {"year": 2024, "aoi": tmp_path / "a.gpkg"})  # the same request resumes
        assert job.finished("map predict", "result") is not None
        with pytest.raises(ConfigError, match=r"other values of year: run it with the same values to resume, or "
                                              r"with --force to start again"):
            job.resume("map predict", {"year": 2023, "aoi": tmp_path / "a.gpkg"})
        job.resume("map predict", {"year": 2023, "aoi": tmp_path / "a.gpkg"}, force=True)  # --force restarts
        assert job.finished("map predict", "result") is None
        job.finish("map predict", "result", [output])
        output.write_bytes(b"other pixels")  # changed since: not done
        assert job.finished("map predict", "result") is None
        job.resume("map hazard", {"cut": 0.5})  # another command of the same folder keeps its own stamps
        job.resume("map hazard", {"cut": 0.6})  # nothing finished: the new values are taken
        assert files.read_json(folder / jobs.REQUEST_FILE)["commands"]["map hazard"]["stamps"] == {"cut": 0.6}
        assert files.read_json(folder / jobs.REQUEST_FILE)["commands"]["map predict"]["stamps"]["year"] == 2023
    finally:
        job.close()


def test_a_kill_during_a_write_never_counts_as_done(tmp_path: Path) -> None:
    folder = tmp_path / "run"
    job = jobs.Job(folder).start()
    try:
        output = tmp_path / "map.tif"
        with pytest.raises(KeyboardInterrupt), files.atomic_path(output) as part:
            part.write_bytes(b"half")
            raise KeyboardInterrupt  # killed while writing the output: no state is written after it
        assert job.finished("map predict", "result") is None and not output.exists()
        state = folder / jobs.STATE_FOLDER / "map-predict.result.json"
        state.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"pixels")
        state.write_text('{"status": "done", "outputs": {', encoding="utf-8")  # killed while writing the state
        assert job.finished("map predict", "result") is None
    finally:
        job.close()


def test_without_a_folder_nothing_is_written_or_resumed(tmp_path: Path, capsys) -> None:
    job = jobs.Job()
    job.start()
    job.progress("tiles", 1, 2)
    job.resume("map predict", {"year": 1})
    job.finish("map predict", "result", [tmp_path / "absent.tif"])
    assert job.finished("map predict", "result") is None
    job.close()
    assert capsys.readouterr().out == "" and list(tmp_path.iterdir()) == []
    assert jobs.current().folder is None


def test_threads_cap_every_library_and_input_stamps(tmp_path: Path) -> None:
    env = {"OMP_NUM_THREADS": "8"}
    jobs.apply_threads(2, env, override=False)
    assert env["OMP_NUM_THREADS"] == "8" and env["MKL_NUM_THREADS"] == env["RAYON_NUM_THREADS"] == "2"
    jobs.apply_threads(1, env)
    assert all(env[name] == "1" for name in jobs.THREAD_VARIABLES)
    with pytest.raises(ConfigError):
        jobs.apply_threads(0, env)
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    assert files.input_stamp(tmp_path / "f.txt") == "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    assert files.input_stamp(tmp_path).startswith("listing:")
    assert files.input_stamp(tmp_path / "absent") is None and files.input_stamp(None) is None


def test_the_stamp_of_a_shapefile_covers_its_attributes_and_coordinate_system(tmp_path: Path) -> None:
    for suffix, text in ((".shp", "shapes"), (".shx", "index"), (".DBF", "kind P"), (".prj", "UTM 29N"),
                         (".sbn", "spatial index"), (".shp.xml", "metadata")):
        (tmp_path / f"stands{suffix}").write_text(text, encoding="utf-8")
    shapefile = tmp_path / "stands.shp"
    assert [p.suffix.lower() for p in files.companion_files(shapefile)] == [".shx", ".dbf", ".prj"]
    first = files.input_stamp(shapefile)
    assert first.startswith("files:")
    (tmp_path / "stands.sbn").write_text("rebuilt by a GIS", encoding="utf-8")
    (tmp_path / "stands.shp.xml").write_text("opened in a GIS", encoding="utf-8")
    assert files.input_stamp(shapefile) == first  # indexes and metadata are not the data
    (tmp_path / "stands.DBF").write_text("kind E", encoding="utf-8")  # an edit of the attributes only
    second = files.input_stamp(shapefile)
    assert second != first
    (tmp_path / "stands.cpg").write_text("UTF-8", encoding="utf-8")
    assert files.input_stamp(shapefile) not in (first, second)
    (tmp_path / "stands.prj").unlink()
    assert files.input_stamp(shapefile) not in (first, second)
