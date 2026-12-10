"""Run folders (SPEC_v1 5.9): the lock, progress events, unit states, cancel and resume.

A command started as ``sfe --run-dir R ...`` works with the run folder ``R``:

- ``run.lock`` holds the PID and start time of the process using the folder.
  A second process is refused (exit 2) while the first runs; a lock whose
  process is gone is taken over, with a line on the console, also when its
  PID now belongs to another process (one that started at another time);
- ``progress.jsonl`` receives every event (``progress``, ``heartbeat``,
  ``warning``, ``output``, ``log``, ``end``) as one JSON line. With
  ``--progress events`` the events also go to standard output as
  ``@@sfe {...}`` lines, with a heartbeat at least every 15 s, for the
  toolbox runner;
- ``request.json`` keeps, under ``commands``, the stamps of each resumable
  command: its parameters and the identity of its inputs. A rerun with the
  same stamps skips the finished units; one with other stamps, while finished
  units exist, is refused naming the keys that differ (exit 2); ``--force``
  clears the command's state;
- ``state/<command>.<unit>.json`` marks a finished unit with the sha256 of
  its outputs and its result. It is written after the outputs, so a process
  killed during a write never leaves a unit marked done;
- ``cancel.request``, written by the toolbox, stops the command at its next
  check (each unit boundary, each progress event), or after 5 s by an
  interrupt of the main thread: exit 5, rerun to resume. The request is
  removed once the command has stopped for it, so a rerun starts afresh.

Without ``--run-dir`` the job of the process has no folder: nothing is
written or resumed, no event is printed, and every command runs as before.
Every file a command writes goes through ``<name>.part`` and a rename
(``base.files.atomic_path``), so a reader never sees half of it; the
processes of the lock are told apart by ``base.processes``.
"""

from __future__ import annotations

import _thread
import contextlib
import json
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Iterable, Mapping, MutableMapping
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Any

from .errors import Cancelled, ConfigError
from .files import read_json, write_json_atomic
from .manifest import sha256_file, utc_now
from .processes import peak_memory_gb, process_alive, process_started

PACKAGE_LOGGER = __name__.split(".")[0]  # every module logs under the package's name

EVENT_PREFIX = "@@sfe "
PROGRESS_MODES = ("text", "events")
REQUEST_FILE = "request.json"
PROGRESS_FILE = "progress.jsonl"
STATE_FOLDER = "state"
CANCEL_FILE = "cancel.request"
LOCK_FILE = "run.lock"
HEARTBEAT_SECONDS = 15.0  # at most this long between two heartbeats in events mode (5.9 asks for 30 s)
CANCEL_POLL_SECONDS = 0.5
CANCEL_GRACE_SECONDS = 5.0  # a command that reaches no check this long after a cancel is interrupted
# every numeric library a run may load, capped by --threads (torch also through torch.set_num_threads)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "GDAL_NUM_THREADS", "RAYON_NUM_THREADS",
)
CANCELLED_MESSAGE = "cancelled through {file}; run the same command again to resume"
# the times of a lock are whole seconds, and Linux gives the start of a process within a second
START_SLACK_SECONDS = 1.0


def apply_threads(threads: int, environ: MutableMapping[str, str] | None = None, *, override: bool = True) -> None:
    """Cap every numeric library at ``threads``; without ``override`` a variable already set is kept."""
    if threads < 1:
        raise ConfigError(f"--threads must be 1 or more, not {threads}")
    env = os.environ if environ is None else environ
    for name in THREAD_VARIABLES:
        if override or not env.get(name):
            env[name] = str(threads)
    torch = sys.modules.get("torch")
    if environ is None and torch is not None and hasattr(torch, "set_num_threads"):
        torch.set_num_threads(threads)


def _pid_reused(pid: int, holder: Mapping[str, Any]) -> bool:
    """Whether the process now running as ``pid`` is not the one that wrote the lock ``holder``.

    The lock holds the start of its process (``process_started``) and the
    time the lock was taken (``started``). A process that started at another
    time, or after the lock was taken, only reuses the PID of one that is gone.
    Unknown times count as the same process.
    """
    begun = process_started(pid)
    if begun is None:
        return False
    recorded = holder.get("process_started")
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
        return abs(begun - float(recorded)) > START_SLACK_SECONDS
    try:
        locked = datetime.fromisoformat(str(holder.get("started"))).timestamp()
    except ValueError:
        return False
    return begun > locked + START_SLACK_SECONDS


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in text.strip()).strip("-") or "unit"


def _plain(value: Any) -> Any:
    """A stamp value as JSON keeps it: paths as text, tuples as lists, keys as text."""
    return json.loads(json.dumps(value, default=str))


class Job:
    """The run of this process: its folder (None without ``--run-dir``), events, cancel and unit states."""

    def __init__(self, folder: str | Path | None = None, *, events: bool = False) -> None:
        self.folder = None if folder is None else Path(folder)
        self.events = events
        self.started = utc_now()
        self._write_lock = threading.Lock()
        self._cancel = threading.Event()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._locked = False
        self._last_check = time.monotonic()
        self._previous_handler: Any = None
        self._handler_installed = False
        self._log_handler: logging.Handler | None = None
        self._started = False

    # ------------------------------------------------------------------ lifetime

    def start(self) -> Job:
        """Create the folder, take its lock and start the watcher (cancel and heartbeats)."""
        if self.folder is None and not self.events:
            return self
        if self.folder is not None:
            if self.folder.exists() and not self.folder.is_dir():
                raise ConfigError(f"--run-dir {self.folder} is a file; give a folder")
            self.folder.mkdir(parents=True, exist_ok=True)
            self._take_lock()
        if threading.current_thread() is threading.main_thread():
            self._previous_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._on_interrupt)
            self._handler_installed = True
        if self.events:  # a logged warning becomes a warning event, so that a shell shows it as one
            self._log_handler = _WarningEvents(self)
            logging.getLogger(PACKAGE_LOGGER).addHandler(self._log_handler)
        self._watcher = threading.Thread(target=self._watch, name="sfe-job-watcher", daemon=True)
        self._watcher.start()
        self._started = True
        return self

    def close(self) -> None:
        """Stop the watcher, emit the end event with the peak memory, restore the interrupt handler, unlock."""
        self._stop.set()
        if self._watcher is not None:
            self._watcher.join(timeout=5)
            self._watcher = None
        if self._started:
            self._started = False
            with contextlib.suppress(Exception):  # the end record must never hide the command's own result
                self.emit("end", peak_memory_gb=peak_memory_gb())
        if self._cancel.is_set() and self.folder is not None:
            (self.folder / CANCEL_FILE).unlink(missing_ok=True)  # consumed: a rerun starts afresh
        if self._log_handler is not None:
            logging.getLogger(PACKAGE_LOGGER).removeHandler(self._log_handler)
            self._log_handler = None
        if self._handler_installed:
            with contextlib.suppress(ValueError, TypeError):
                signal.signal(signal.SIGINT, self._previous_handler)
            self._handler_installed = False
        if self._locked and self.folder is not None:
            (self.folder / LOCK_FILE).unlink(missing_ok=True)
            self._locked = False

    def _take_lock(self) -> None:
        assert self.folder is not None
        path = self.folder / LOCK_FILE
        record = {"pid": os.getpid(), "started": self.started, "process_started": process_started(os.getpid())}
        for _attempt in range(3):
            try:
                handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                holder = read_json(path) or {}
                held = holder.get("pid")
                pid = held if isinstance(held, int) else 0
                alive = bool(pid) and pid != os.getpid() and process_alive(pid)
                reused = alive and _pid_reused(pid, holder)
                if alive and not reused:
                    raise ConfigError(
                        f"the run folder {self.folder} is in use by process {pid} (started "
                        f"{holder.get('started', '?')}): wait for it to end, or end it and run again"
                    ) from None
                path.unlink(missing_ok=True)
                if pid != os.getpid():
                    self.log(f"took over the lock of process {pid or '?'} (started {holder.get('started', '?')}), "
                             "which is no longer running" + (f"; PID {pid} is now another process" if reused else ""))
                continue
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(record))
            self._locked = True
            return
        raise ConfigError(f"could not take the lock {path}")

    # ------------------------------------------------------------------ events

    def emit(self, event: str, **fields: Any) -> None:
        """Record an event in ``progress.jsonl``; in events mode, print it as an ``@@sfe`` line too."""
        if self.folder is None and not self.events:
            return
        record = {"event": event, **{key: value for key, value in fields.items() if value is not None}}
        with self._write_lock:
            if self.folder is not None:
                with (self.folder / PROGRESS_FILE).open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"time": utc_now(), **record}, default=str, ensure_ascii=False) + "\n")
            if self.events:
                sys.stdout.write(EVENT_PREFIX + json.dumps(record, default=str, ensure_ascii=False) + "\n")
                sys.stdout.flush()

    def progress(self, phase: str, done: int, total: int, message: str = "") -> None:
        """A progress event (``done`` of ``total`` in ``phase``), then a cancel check."""
        self.emit("progress", phase=phase, done=int(done), total=int(total), message=message or None)
        if self.folder is not None and not self.events and sys.stderr.isatty():
            sys.stderr.write(f"{phase}: {done}/{total} {message}".rstrip() + "\n")
        self.check()

    def warning(self, text: str) -> None:
        """A warning event (the command prints its warnings itself)."""
        self.emit("warning", message=text)

    def output(self, key: str, path: str | Path) -> None:
        """An output event: a file the command wrote."""
        self.emit("output", key=key, path=str(path))

    def log(self, text: str) -> None:
        """A line about the run itself (lock, resume, cancel): on the console and in ``progress.jsonl``."""
        if self.folder is None:
            return
        self.emit("log", message=text)
        with self._write_lock:
            sys.stdout.write(f"run folder: {text}\n")
            sys.stdout.flush()

    # ------------------------------------------------------------------ cancel

    def cancel_requested(self) -> bool:
        """Whether ``cancel.request`` exists in the run folder (once seen, it stays seen)."""
        if self.folder is not None and not self._cancel.is_set() and (self.folder / CANCEL_FILE).is_file():
            self._cancel.set()
        return self._cancel.is_set()

    def check(self) -> None:
        """A safe point: raise Cancelled (exit 5) when the run was cancelled."""
        self._last_check = time.monotonic()
        if self.cancel_requested():
            raise Cancelled(CANCELLED_MESSAGE.format(file=CANCEL_FILE))

    def _on_interrupt(self, signum: int, frame: FrameType | None) -> None:
        if self._cancel.is_set():
            raise Cancelled(CANCELLED_MESSAGE.format(file=CANCEL_FILE))
        raise KeyboardInterrupt

    def _watch(self) -> None:
        beat = time.monotonic() + HEARTBEAT_SECONDS
        seen: float | None = None
        interrupted = False
        while not self._stop.wait(CANCEL_POLL_SECONDS):
            now = time.monotonic()
            if self.events and now >= beat:
                with contextlib.suppress(Exception):
                    self.emit("heartbeat")
                beat = now + HEARTBEAT_SECONDS
            if not self.cancel_requested():
                continue
            seen = now if seen is None else seen
            if not interrupted and self._handler_installed and now - max(seen, self._last_check) >= CANCEL_GRACE_SECONDS:
                interrupted = True  # no safe point reached in time: stop the main thread where it is
                _thread.interrupt_main()

    # ------------------------------------------------------------------ resume

    def resume(self, command: str, stamps: Mapping[str, Any], *, force: bool = False) -> None:
        """Compare ``stamps`` with those the run folder holds for ``command``, then record them.

        Equal stamps keep the finished units. Other stamps clear them when none
        is finished; while one is, they are refused naming the keys that differ
        (ConfigError, exit 2). ``force`` clears the command's state first.
        """
        if self.folder is None:
            return
        request = read_json(self.folder / REQUEST_FILE) or {}
        commands = request.get("commands") if isinstance(request.get("commands"), dict) else {}
        assert isinstance(commands, dict)
        previous = commands.get(command, {}).get("stamps") if isinstance(commands.get(command), dict) else None
        new = _plain(dict(stamps))
        if force:
            if self._finished_units(command):
                self.log(f"the finished units of `{command}` are cleared: the run starts again")
            self.clear(command)
        elif previous is not None and previous != new:
            if self._finished_units(command):
                keys = sorted(k for k in set(previous) | set(new) if previous.get(k) != new.get(k))
                raise ConfigError(
                    f"the run folder {self.folder} holds finished work of `{command}` made with other values of "
                    f"{', '.join(keys)}: run it with the same values to resume, or with --force to start again"
                )
            self.clear(command)
        commands[command] = {"stamps": new, "recorded": utc_now()}
        request["commands"] = commands
        write_json_atomic(self.folder / REQUEST_FILE, request)

    def _state(self, command: str, unit: str) -> Path:
        assert self.folder is not None
        return self.folder / STATE_FOLDER / f"{_slug(command)}.{_slug(unit)}.json"

    def _finished_units(self, command: str) -> list[Path]:
        assert self.folder is not None
        folder = self.folder / STATE_FOLDER
        return sorted(folder.glob(f"{_slug(command)}.*.json")) if folder.is_dir() else []

    def clear(self, command: str) -> None:
        """Remove the unit states of ``command``."""
        if self.folder is not None:
            for path in self._finished_units(command):
                path.unlink(missing_ok=True)

    def finished(self, command: str, unit: str) -> dict[str, Any] | None:
        """The record of a unit finished earlier, when every output it lists is still there unchanged; else None."""
        if self.folder is None:
            return None
        record = read_json(self._state(command, unit))
        if not record or record.get("status") != "done" or not isinstance(record.get("outputs"), dict):
            return None
        for path, digest in record["outputs"].items():
            if not Path(path).is_file() or sha256_file(path) != digest:
                return None
        return record

    def finish(self, command: str, unit: str, outputs: Iterable[str | Path],
               result: Mapping[str, Any] | None = None) -> None:
        """Mark a unit done, with the sha256 of its outputs (which must exist) and its result."""
        if self.folder is None:
            return
        hashes = {str(path): sha256_file(path) for path in outputs}
        write_json_atomic(self._state(command, unit),
                          {"status": "done", "finished": utc_now(), "outputs": hashes, "result": _plain(result or {})})


class _WarningEvents(logging.Handler):
    """The package's log records in events mode: a warning as a warning event only (a shell shows it once, as a
    warning, and keeps it out of the lines that explain a failure); any other record on stderr, as Python's
    last-resort handler would print it."""

    def __init__(self, job: Job) -> None:
        super().__init__(logging.WARNING)
        self.job = job

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)
            if record.levelno == logging.WARNING:
                self.job.warning(text)
            else:
                sys.stderr.write(text + "\n")
                sys.stderr.flush()
        except Exception:  # noqa: BLE001 - logging must never end a command
            self.handleError(record)


_CURRENT = Job()


def current() -> Job:
    """The job of this process (one without a folder unless ``--run-dir`` was given)."""
    return _CURRENT


def open_job(folder: str | Path | None, *, events: bool = False) -> Job:
    """Start the job of this process; the previous one is closed first."""
    global _CURRENT
    _CURRENT.close()
    job = Job(folder, events=events)
    _CURRENT = job
    job.start()
    return job


def close_job() -> None:
    """Close the job of this process and go back to one without a folder."""
    global _CURRENT
    job, _CURRENT = _CURRENT, Job()
    job.close()


__all__ = [
    "CANCEL_FILE",
    "EVENT_PREFIX",
    "LOCK_FILE",
    "PROGRESS_FILE",
    "PROGRESS_MODES",
    "REQUEST_FILE",
    "STATE_FOLDER",
    "THREAD_VARIABLES",
    "Job",
    "apply_threads",
    "close_job",
    "current",
    "open_job",
]
