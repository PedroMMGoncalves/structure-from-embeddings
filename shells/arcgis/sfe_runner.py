"""Run the package commands of a toolbox tool in the package's own Python.

Standard library only, importable by ArcGIS Pro's Python and tested without ArcGIS. The runner reads and saves the
toolbox settings (the Python, the workspace and the threads, in ``toolbox.json``), builds the child's environment
(ArcGIS's Python and GDAL variables removed, UTF-8 output, every numeric library capped at the thread count, 1 by
default), starts each command as ``<python> -m structure_from_embeddings.cli --run-dir <run> --progress events
--threads <n> <group> <command> ...``, streams its lines to the caller and to ``run.log`` in the run folder,
passes its ``@@sfe`` events on (the progressor), reads the JSON result each command writes (``--json-out``) and
writes the tool's ``summary.json``.

Secrets (the password of tool 0.2) never reach an argument list, a log or
a file: the caller gives them per call (``run_calls(secrets=...)``), the
runner adds them to that child's environment only and drops its own copy
once the child has started.

Cancel: when the caller says the user cancelled, the runner writes
``cancel.request`` in the run folder; the child stops at its next safe point
and exits 5. After 10 s the process tree is killed (``taskkill /T /F``).
Rerunning the tool with the same output resumes. The runner never imports
the package: the command line is the only contract.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

PACKAGE_MODULE = "structure_from_embeddings.cli"
SETTINGS_NAME = "toolbox.json"
APP_FOLDER = "structure-from-embeddings"
PYTHON_ENV = "SFE_PYTHON"
WORKSPACE_ENV = "SFE_WORKSPACE"
SETUP_FIRST = "Run 0.1 Check Settings first."
NO_PYTHON = "No Python at {python}: run install.ps1 or pick the environment's python.exe"
EXIT_HEADERS = {
    0: "Done",
    1: "Internal error",
    2: "Input or configuration problem",
    3: "Data problem",  # a rerun resumes a failed build, whose message says so, but cannot mend an input
    4: "Not enough disk or memory",
    5: "Cancelled: rerun to resume",
}
CANCELLED = 5
# the command-line words a package message may use, and what to do in ArcGIS Pro instead (one line each)
PRO_WORDS = (
    ("--force", "allow geoprocessing to overwrite outputs to start again"),
    ("sfe config set", "run 0.1 Check Settings to change the settings"),
    ("sfe config accounts", "run 0.2 Manage Accounts"),
    ("--allow-above-budget", "tick Allow downloads above 20 GB in 1.4 Build LiDAR Landscapes"),
)
# the tools whose overwrite setting is not --force (1.4 resumes), and what to do there instead of --force
NOT_FORCED = {"1.4": "delete the landscape's folder in <workspace>\\landscapes to build it again"}
MODEL_TOOLS = ("2.1", "2.2")  # their limits are a model's: they make no map
EVENT_PREFIX = "@@sfe "
MAX_MESSAGES = 200  # lines a run shows in the messages pane; all of them go to run.log
TAIL_LINES = 20
SUMMARY_LINES = 6
RUN_LOG = "run.log"
CANCEL_FILE = "cancel.request"
SUMMARY_FILE = "summary.json"
REQUEST_FILE = "request.json"
CANCEL_WAIT_S = 10.0  # from the cancel request to the kill of the process tree
SILENCE_S = 120.0  # "Still running" after this long without a line or a progress event
POLL_S = 0.25
# variables ArcGIS Pro sets for its own Python, GDAL and notebooks: inherited, they make another environment load
# the wrong PROJ and GDAL data, or a matplotlib backend it lacks (every map command failed, toolbox trial)
INHERITED_TO_DROP = (
    "PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "GDAL_DATA", "GDAL_DRIVER_PATH",
    "PROJ_LIB", "PROJ_DATA", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "MPLBACKEND",
)
WARNING_PREFIX = "warning: "  # the package echoes its warnings so, beside their events
THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "GDAL_NUM_THREADS", "RAYON_NUM_THREADS",
)
_END = object()


class RunnerError(Exception):
    """A problem before any command starts (settings, interpreter); shown as an input problem."""


@dataclass(frozen=True)
class Settings:
    python: str
    workspace: str | None
    threads: int = 1


@dataclass
class Outcome:
    """How a tool's commands ended: the exit code of the last one run, its header, and what they reported."""

    code: int
    header: str
    results: list[dict[str, object]] = field(default_factory=list)
    tail: list[str] = field(default_factory=list)
    log: str | None = None
    progress: dict[str, object] | None = None  # the last progress event
    peak_memory_gb: float | None = None
    missed: list[str] = field(default_factory=list)  # the by-products that were not made, one warning each
    shown: list[str] = field(default_factory=list)  # the lines and warnings shown while it ran: not shown again


def settings_path(environ: Mapping[str, str] | None = None) -> Path:
    """``%LOCALAPPDATA%\\structure-from-embeddings\\toolbox.json`` (the home folder off Windows)."""
    env = os.environ if environ is None else environ
    base = env.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / APP_FOLDER / SETTINGS_NAME


def saved_settings(environ: Mapping[str, str] | None = None) -> dict[str, object]:
    """What ``toolbox.json`` holds, or an empty mapping; never raises (the dialogs read it)."""
    path = settings_path(environ)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def has_settings(environ: Mapping[str, str] | None = None) -> bool:
    """Whether a Python is set, by ``SFE_PYTHON`` or by tool 0.1."""
    env = os.environ if environ is None else environ
    return bool(env.get(PYTHON_ENV) or saved_settings(env).get("python"))


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """The Python, workspace and threads of the toolbox; ``SFE_PYTHON`` and ``SFE_WORKSPACE`` win.

    RunnerError when no Python is set, or the one set does not exist.
    """
    env = os.environ if environ is None else environ
    saved = saved_settings(env)
    python = env.get(PYTHON_ENV) or saved.get("python")
    if not python:
        raise RunnerError(SETUP_FIRST)
    if not os.path.isfile(str(python)):
        raise RunnerError(NO_PYTHON.format(python=python))
    workspace = env.get(WORKSPACE_ENV) or saved.get("workspace")
    threads = saved.get("threads", 1)
    return Settings(str(python), str(workspace) if workspace else None,
                    threads if isinstance(threads, int) and threads > 0 else 1)


def save_settings(python: str, workspace: str, threads: int, device: str = "auto",
                  environ: Mapping[str, str] | None = None, *, keep_point_clouds: bool | None = None) -> Path:
    """Write ``toolbox.json`` (through ``toolbox.json.part``): what the other tools run with.

    ``keep_point_clouds`` (when given) is the default of the tick of 1.4.
    """
    path = settings_path(environ)
    record = {**saved_settings(environ), "python": str(python), "workspace": str(workspace),
              "threads": int(threads), "device": str(device), "saved": _now()}
    if keep_point_clouds is not None:
        record["keep_point_clouds"] = bool(keep_point_clouds)
    _write_json(path, record)
    return path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=2), encoding="utf-8")
    part.replace(path)


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def child_environment(environ: Mapping[str, str] | None = None, threads: int = 1) -> dict[str, str]:
    """The child's environment: ArcGIS's variables removed, UTF-8 and unbuffered output, plain usage errors.

    Every numeric library is capped at ``threads``: the machine may be shared.
    """
    env = dict(os.environ if environ is None else environ)
    for name in INHERITED_TO_DROP:
        env.pop(name, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TYPER_USE_RICH"] = "0"
    for name in THREAD_VARIABLES:
        env[name] = str(max(int(threads), 1))
    return env


def command_line(python: str, argv: Sequence[str], *, run_dir: str | Path | None = None,
                 threads: int | None = None, progress: str | None = None) -> list[str]:
    """``<python> -m structure_from_embeddings.cli [--run-dir R --progress P --threads N] <argv>``."""
    head = [str(python), "-m", PACKAGE_MODULE]
    if run_dir is not None:
        head.append(f"--run-dir={run_dir}")
    if progress is not None:
        head.append(f"--progress={progress}")
    if threads is not None:
        head.append(f"--threads={max(int(threads), 1)}")
    return [*head, *[str(part) for part in argv]]


def header(code: int) -> str:
    """The header of an exit code; an unknown code is an internal error."""
    return EXIT_HEADERS.get(code, EXIT_HEADERS[1])


def error_header(code: int) -> str:
    """The one form of an error's first line, in the closing messages and before a run: ``<header> (exit n)``."""
    return f"{header(code)} (exit {code})"


def in_pro_words(lines: Sequence[str], tool: str | None = None) -> list[str]:
    """For each command-line word of ``PRO_WORDS`` in ``lines``, what to do in ArcGIS Pro instead, once; for
    ``--force`` in a tool of ``NOT_FORCED``, whose overwrite setting does not pass it, that tool's own line."""
    text = " ".join(lines)
    return [f"In ArcGIS Pro: {NOT_FORCED.get(tool or '', pro) if word == '--force' else pro} ({word} on the "
            "command line)." for word, pro in PRO_WORDS if word in text]


def option_value(argv: Sequence[str], flag: str) -> str | None:
    """The value of ``--flag=value`` or ``--flag value`` in an argument list, or None."""
    for index, part in enumerate(argv):
        if part.startswith(flag + "="):
            return part.split("=", 1)[1]
        if part == flag and index + 1 < len(argv):
            return argv[index + 1]
    return None


def parse_event(line: str) -> dict[str, object] | None:
    """An event line of the package (``@@sfe {...}``) as a mapping, or None for an ordinary line."""
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        event = json.loads(line[len(EVENT_PREFIX):])
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def request_cancel(run_dir: str | Path) -> Path:
    """Write ``cancel.request`` in the run folder: the child stops at its next safe point."""
    path = Path(run_dir) / CANCEL_FILE
    _write_json(path, {"requested": _now(), "by": "toolbox"})
    return path


def kill_tree(pid: int) -> None:
    """Kill a process and every process it started (Windows: ``taskkill /PID <pid> /T /F``)."""
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False,
                       creationflags=flags, timeout=60)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _pump(stream: object, lines: queue.Queue[object]) -> None:
    try:
        for raw in stream:
            lines.put(raw)
    finally:
        lines.put(_END)


def run(
    command: Sequence[str],
    on_line: Callable[[str], None],
    *,
    env: Mapping[str, str],
    cwd: str | None = None,
    log: Path | None = None,
    on_event: Callable[[dict[str, object]], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    run_dir: str | Path | None = None,
    on_silence: Callable[[float], None] | None = None,
    secret: MutableMapping[str, str] | None = None,
) -> tuple[int, list[str]]:
    """Run one command, passing each non-empty line to ``on_line`` (events to ``on_event``).

    ``secret`` holds variables for this child's environment only (``SFE_SECRET``):
    they are added to the copy the child gets and removed from it, and from
    ``secret``, once the child has started.

    Every line is appended to ``log``. ``cancelled`` is polled while the
    command runs: once it says yes, ``cancel.request`` is written in
    ``run_dir`` and, if the command has not ended 10 s later, its process
    tree is killed and the exit code is 5. ``on_silence`` is told the elapsed
    seconds after each 120 s without a line or a progress event. Returns the
    exit code and the lines.
    """
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    child_env = dict(env)
    child_env.update(secret or {})
    try:
        process = subprocess.Popen(  # noqa: S603 - the command is built from the tool registry
            list(command), cwd=cwd, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=flags, start_new_session=os.name != "nt",
        )
    except OSError as exc:
        raise RunnerError(f"could not start {command[0]}: {exc}") from exc
    finally:
        for name in list(secret or {}):  # the child has its own copy now
            child_env.pop(name, None)
            if secret is not None:
                secret.pop(name, None)
        del child_env
    pending: queue.Queue[object] = queue.Queue()
    reader = threading.Thread(target=_pump, args=(process.stdout, pending), daemon=True)
    reader.start()
    lines: list[str] = []
    handle = log.open("a", encoding="utf-8") if log is not None else None
    started = last = time.monotonic()
    asked: float | None = None
    killed: float | None = None
    try:
        while True:
            try:
                raw = pending.get(timeout=POLL_S)
            except queue.Empty:
                raw = None
            if raw is _END:
                break
            now = time.monotonic()
            if isinstance(raw, str):
                line = raw.rstrip()
                if handle is not None:
                    handle.write(line + "\n")
                    handle.flush()
                event = parse_event(line) if line else None
                if event is not None:
                    if event.get("event") != "heartbeat":
                        last = now
                    if on_event is not None:
                        on_event(event)
                elif line:
                    last = now
                    lines.append(line)
                    on_line(line)
            if asked is None and cancelled is not None and run_dir is not None and cancelled():
                asked = now
                request_cancel(run_dir)
                on_line("Cancel requested: the command stops at its next safe point.")
            if asked is not None and killed is None and now - asked >= CANCEL_WAIT_S and process.poll() is None:
                killed = now
                kill_tree(process.pid)
                on_line(f"The command did not stop within {CANCEL_WAIT_S:g} s: its processes were ended.")
            if killed is not None and process.poll() is not None and now - killed >= 5.0:
                break  # a survivor still holds the pipe; the command itself has ended
            if on_silence is not None and now - last >= SILENCE_S:
                on_silence(now - started)
                last = now
    finally:
        if handle is not None:
            handle.close()
    code = process.wait()
    if process.stdout is not None and not reader.is_alive():
        process.stdout.close()
    return (CANCELLED if killed is not None else int(code)), lines


def write_request(run_dir: str | Path, tool: str, values: Mapping[str, object], argv: Sequence[Sequence[str]],
                  contract: int) -> Path:
    """``request.json`` in the run folder: the tool, its plain values, the argument lists and the contract.

    The stamps the package keeps there for each command (``commands``) stay.
    """
    path = Path(run_dir) / REQUEST_FILE
    previous = _read_json(path) or {}
    record = {
        **{key: value for key, value in previous.items() if key == "commands"},
        "tool": tool,
        "parameters": {k: (v if isinstance(v, (bool, int, float, str)) or v is None else str(v))
                       for k, v in values.items()},
        "argv": [list(map(str, a)) for a in argv], "toolbox_contract": contract, "requested": _now(),
    }
    _write_json(path, record)
    return path


def run_calls(
    calls: Sequence[Sequence[str]],
    prefix: Sequence[str],
    on_message: Callable[[str, str], None],
    *,
    run_dir: str | Path,
    env: Mapping[str, str],
    cancelled: Callable[[], bool] | None = None,
    on_event: Callable[[dict[str, object]], None] | None = None,
    tool: str | None = None,
    secrets: MutableMapping[int, MutableMapping[str, str]] | None = None,
    byproducts: Sequence[str] = (),
) -> Outcome:
    """Run a tool's commands in order, stopping at the first that fails or is cancelled.

    ``secrets`` maps the number of a call to the variables only its child
    gets (the module docstring); every entry is dropped when the calls end.

    ``prefix`` starts every command (``command_line(python, [], run_dir=...)``). Every call must carry
    ``--json-out``: one without it is an internal error of the tool (exit 1, naming the call), and nothing runs.
    Each command line is echoed, its lines are shown (at most ``MAX_MESSAGES`` in all) and logged to ``run.log``;
    its ``--json-out`` result is read. Exit 0 without that result, or with a listed output that does not exist, is
    an internal error. A ``cancel.request`` left by an earlier run is removed first. The tool's ``summary.json``
    is written at the end, whatever the outcome.

    ``byproducts`` holds one text for each of the last calls, which make something drawn from the tool's outputs
    (the sheet of 3.3). When such a call fails or is cancelled, or the run is cancelled before it, the outputs
    made before it stand: the run keeps their exit (0, Done), and ``"<reason> (exit n): <text>"`` joins
    ``missed``, shown as a warning and recorded in ``summary.json``. A cancel also skips the by-products after it.
    """
    if len(byproducts) > len(calls):
        raise ValueError(f"{len(byproducts)} by-products for {len(calls)} calls")
    folder = Path(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / CANCEL_FILE).unlink(missing_ok=True)
    log = folder / RUN_LOG
    result_paths = [option_value(argv, "--json-out") for argv in calls]
    unread = [subprocess.list2cmdline([str(part) for part in argv])
              for argv, path in zip(calls, result_paths, strict=True) if not path]
    if unread:
        outcome = Outcome(1, header(1), log=str(log),
                          tail=[f"the tool calls `{line}` without --json-out: its result could not be read"
                                for line in unread])
        if secrets is not None:
            secrets.clear()
        write_summary(folder, tool, outcome)
        return outcome
    shown = [0]

    def show(text: str) -> None:
        if text.lower().startswith(WARNING_PREFIX):  # a command prints its warnings: one warning each
            return warn(text[len(WARNING_PREFIX):])
        shown[0] += 1
        if shown[0] < MAX_MESSAGES:
            on_message("message", text)
            outcome.shown.append(text)
        elif shown[0] == MAX_MESSAGES:
            on_message("message", f"... more lines in {log}")

    def warn(text: str) -> None:
        if text not in warned:  # each command may repeat a note on the same registry
            warned.append(text)
            outcome.shown.append(text)
            on_message("warning", text)

    outcome = Outcome(0, header(0), log=str(log))
    warned: list[str] = []

    def event(record: dict[str, object]) -> None:
        if record.get("event") == "progress":
            outcome.progress = record
        elif record.get("event") == "end" and isinstance(record.get("peak_memory_gb"), (int, float)):
            peak = float(record["peak_memory_gb"])
            outcome.peak_memory_gb = max(peak, outcome.peak_memory_gb or 0.0)
        elif record.get("event") == "warning" and record.get("message"):
            warn(str(record["message"]))
        if on_event is not None:
            on_event(record)

    def silence(seconds: float) -> None:
        on_message("message", f"Still running ({seconds / 60:.0f} min).")

    first_byproduct = len(calls) - len(byproducts)
    for index, (argv, result_path) in enumerate(zip(calls, result_paths, strict=True)):
        later = byproducts[max(index - first_byproduct, 0):]  # the by-products from this call on
        if cancelled is not None and cancelled():
            if index >= first_byproduct:
                outcome.missed += [_missed(CANCELLED, text) for text in later]
            else:
                outcome.code, outcome.header, outcome.tail = CANCELLED, header(CANCELLED), _units_done(outcome)
            break
        command = [*prefix, *argv]
        on_message("message", subprocess.list2cmdline(command))
        secret = secrets.pop(index, None) if secrets is not None else None
        code, lines = run(command, show, env=env, log=log, on_event=event, cancelled=cancelled, run_dir=folder,
                          on_silence=silence, secret=secret)
        # the lines that may explain a failure, without the warnings: Pro showed a registry note first in the
        # tail as the run's error, instead of the refusal under it (toolbox trial)
        tail = [line for line in lines if line not in warned and not line.lower().startswith(WARNING_PREFIX)]
        tail = tail[-TAIL_LINES:]
        if code == CANCELLED or (cancelled is not None and code != 0 and cancelled()):
            code, tail = CANCELLED, _units_done(outcome)
        elif code == 0:
            result = _read_json(Path(str(result_path)))
            missing = [str(p) for p in ((result or {}).get("outputs") or {}).values()
                       if not Path(str(p)).exists()]
            if result is not None and not missing:
                outcome.results.append(result)
                continue
            code = 1
            tail.append(f"the command ended without its result {result_path}" if result is None
                        else f"the result lists outputs that do not exist: {', '.join(missing)}")
        if index < first_byproduct:
            outcome.code, outcome.header, outcome.tail = code, header(code), tail
            break
        outcome.missed.append(_missed(code, later[0]))
        outcome.tail = tail  # kept in summary.json; the lines were shown as they came
        if code == CANCELLED:
            outcome.missed += [_missed(CANCELLED, text) for text in later[1:]]
            break
    (folder / CANCEL_FILE).unlink(missing_ok=True)  # a request the child did not consume must not stop a rerun
    if secrets is not None:
        secrets.clear()  # the calls that did not run never get theirs
    write_summary(folder, tool, outcome)
    return outcome


def _missed(code: int, text: str) -> str:
    """The warning of a by-product that was not made: ``Cancelled (exit 5): <text>``."""
    return f"{header(code).split(':')[0]} (exit {code}): {text}"


def _units_done(outcome: Outcome) -> list[str]:
    progress = outcome.progress or {}
    if "done" in progress and "total" in progress:
        return [f"{progress['done']} of {progress['total']} done in {progress.get('phase', 'the last step')}."]
    return []


def _collect(outcome: Outcome) -> dict[str, object]:
    """What a run's results say together, for ``summary.json`` and the closing messages alike: the ``outputs``
    of every command, at most ``SUMMARY_LINES`` ``summary`` lines in all, the ``warnings`` (the by-products not
    made first, each text once), the ``limits`` of the last product that states them and the last ``test``."""
    outputs: dict[str, object] = {}
    summary: list[str] = []
    warnings: list[str] = list(outcome.missed)
    limits: list[object] = []
    test: object = None
    for result in outcome.results:
        outputs.update(result.get("outputs") or {})
        summary += [str(line) for line in result.get("summary") or []]
        warnings += [str(t) for t in result.get("warnings") or [] if str(t) not in warnings]
        limits = list(result.get("limits") or []) or limits
        test = result.get("test") if result.get("test") is not None else test
    return {"outputs": outputs, "summary": summary[:SUMMARY_LINES], "warnings": warnings, "limits": limits,
            "test": test}


def write_summary(run_dir: str | Path, tool: str | None, outcome: Outcome) -> Path:
    """``summary.json``: the tool, status, outputs, at most 6 summary lines, warnings, limits, test, peak memory.

    ``missed`` lists the by-products that were not made (``run_calls``); they
    also open the warnings.
    """
    status = "success" if outcome.code == 0 else "partial" if outcome.code in (3, 4, CANCELLED) else "error"
    path = Path(run_dir) / SUMMARY_FILE
    _write_json(path, {  # outputs, summary, warnings, limits and test from _collect, in this order
        "tool": tool, "status": status, "exit": outcome.code, "header": outcome.header, **_collect(outcome),
        "missed": list(outcome.missed), "peak_memory_gb": outcome.peak_memory_gb, "tail": outcome.tail,
        "finished": _now(),
    })
    return path


def final_messages(outcome: Outcome, tool: str | None = None) -> list[tuple[str, str]]:
    """The closing messages of a run: header, summary, warnings, limits and the log; errors end with the tail,
    and with what to do in ArcGIS Pro for a command-line word the tail holds (``in_pro_words`` of ``tool``).

    Each item is ``(kind, text)``, kind ``message``, ``warning`` or ``error``. The summary, warnings and limits
    are those of ``summary.json`` (`_collect`): at most 6 summary lines for the run, as SPEC_v1 4.2 says.
    """
    out: list[tuple[str, str]] = []
    if outcome.code == CANCELLED:
        out.append(("warning", outcome.header))
        out += [("warning", line) for line in outcome.tail]
    elif outcome.code != 0:
        out.append(("error", error_header(outcome.code)))
        out += [("error", line) for line in [*outcome.tail, *in_pro_words(outcome.tail, tool)]]
    else:
        out.append(("message", outcome.header))
    collected = _collect(outcome)  # without what the run showed already: Pro listed it twice (Pro check)
    out += [("message", line) for line in collected["summary"] if line not in outcome.shown]
    out += [("warning", text) for text in collected["warnings"] if text not in outcome.shown]  # missed first
    if collected["limits"]:  # one heading and numbered lines, as on the map sheet
        out.append(("message", f"Limits of this {'model' if tool in MODEL_TOOLS else 'map'}:"))
        out += [("message", f"{number}. {line}") for number, line in enumerate(collected["limits"], 1)]
    if outcome.log:
        out.append(("message", f"Log: {outcome.log}"))
    return out

