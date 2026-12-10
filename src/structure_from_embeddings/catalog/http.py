"""One way to fetch a remote file: the package User-Agent and a ``.part`` file until it is complete.

``requests`` is imported through `require` inside the functions only, so the
catalog modules that read `USER_AGENT` stay importable on a core install
without the ``dgt`` extra.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__
from ..base.optional import require

USER_AGENT = (
    f"structure-from-embeddings/{__version__} (research; github.com/PedroMMGoncalves/structure-from-embeddings)"
)
_CHUNK = 1 << 20


def download_to(
    url: str,
    destination: Path,
    *,
    timeout: float = 120.0,
    session: Any = None,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Fetch ``url`` into ``destination`` through ``<destination>.part`` and return ``destination``.

    http(s): a streamed GET with `USER_AGENT` (through ``session`` when one is
    given); any status other than 200 raises ``requests.HTTPError``. ftp: urllib, whose
    errors are OSErrors. The ``.part`` file is removed on any failure, so an
    interrupted download never looks complete; the caller decides what a
    failure means.
    """
    partial = destination.with_name(destination.name + ".part")
    try:
        if url.lower().startswith("ftp://"):
            import shutil  # noqa: PLC0415
            import urllib.request  # noqa: PLC0415

            with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as handle:  # noqa: S310
                shutil.copyfileobj(response, handle, _CHUNK)
        else:
            client = session if session is not None else require("requests", extra="dgt", feature="downloads")
            with client.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as response:
                response.raise_for_status()
                if response.status_code != 200:  # 204, 206 or an unfollowed 3xx: not the whole file
                    raise require("requests", extra="dgt", feature="downloads").HTTPError(
                        f"HTTP {response.status_code} is not a whole file: {url}", response=response
                    )
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=_CHUNK):
                        handle.write(chunk)
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if log:
        log(f"downloaded {destination.name}")
    return destination


BACKOFF_S = (2.0, 4.0, 8.0)  # the waits before the first, second and third retry (SPEC_v1 5.1.4); then doubling
CHECK_SECONDS = 5.0  # a cancel is checked at least this often in a wait or a transfer (SPEC_v1 5.9)
JITTER_S = 1.0  # at most this much is added to each wait, so that parallel retries spread out
MAX_RETRY_AFTER_S = 600.0  # a Retry-After longer than this is cut to it
RETRY_CODES = (429, 500, 502, 503, 504)  # answers worth a retry; 429 and 503 may carry Retry-After


def retry_after_seconds(value: str | None, now: float | None = None) -> float | None:
    """The wait a ``Retry-After`` header asks for (seconds, or an HTTP date), at most 10 minutes; None if unreadable."""
    if not value:
        return None
    text = value.strip()
    if text.isdigit():
        return min(float(text), MAX_RETRY_AFTER_S)
    import email.utils  # noqa: PLC0415
    import time  # noqa: PLC0415

    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, min(when.timestamp() - (time.time() if now is None else now), MAX_RETRY_AFTER_S))


def backoff_seconds(retry: int, *, retry_after: float | None = None,
                    jitter: Callable[[float, float], float] | None = None) -> float:
    """The wait before retry number ``retry`` (0 for the first): ``Retry-After`` when the server gave one,
    else 2, 4 and 8 s (doubling after that), plus a random jitter of at most 1 s."""
    import random  # noqa: PLC0415

    if retry_after is not None:
        return retry_after
    base = BACKOFF_S[retry] if retry < len(BACKOFF_S) else BACKOFF_S[-1] * 2.0 ** (retry - len(BACKOFF_S) + 1)
    return base + (jitter or random.uniform)(0.0, JITTER_S)


def wait_checked(seconds: float, sleep: Callable[[float], None], *, check: Callable[[], None] | None = None,
                 halted: Callable[[], bool] | None = None, step: float = CHECK_SECONDS) -> bool:
    """Wait ``seconds`` through ``sleep``, so that a long wait (a Retry-After of minutes) does not hold a cancel.

    With ``check`` (the run's cancel check, which raises) or ``halted``, the
    wait goes in slices of at most ``step`` seconds, and both are asked
    before each slice and at the end. False as soon as ``halted()`` is true,
    else True.
    """
    if check is None and halted is None:
        sleep(seconds)
        return True
    left = max(float(seconds), 0.0)
    while True:
        if check is not None:
            check()
        if halted is not None and halted():
            return False
        if left <= 0.0:
            return True
        piece = min(left, step) if step > 0.0 else left
        sleep(piece)
        left -= piece


FTP_NOT_IMPLEMENTED = (500, 502, 504)  # replies of a server that does not know a command
FTP_LOGIN_REFUSED = 530  # an FTP server that is reached and turns the login down


def ftp_code(error: BaseException) -> int | None:
    """The reply code an ``ftplib`` error starts with (550 for ``550 no such file``), or None."""
    text = str(error).strip()
    return int(text[:3]) if text[:3].isdigit() else None


def ftp_size(url: str, *, timeout: float = 60.0) -> int | None:
    """The size an FTP server gives for the file of an ``ftp://`` URL: its login and one SIZE, no transfer.

    The login is anonymous unless the URL names a user; the folders are
    entered as urllib enters them. None when the server does not implement
    SIZE (it answered the login). An ``ftplib.Error`` (its reply, the code
    first: `ftp_code`), OSError or EOFError otherwise.
    """
    import ftplib  # noqa: PLC0415
    from urllib.parse import unquote, urlsplit  # noqa: PLC0415

    parts = urlsplit(url)
    folders, _, name = parts.path.lstrip("/").rpartition("/")
    with ftplib.FTP(timeout=timeout) as ftp:
        ftp.connect(parts.hostname or "", parts.port or ftplib.FTP_PORT, timeout=timeout)
        ftp.login(unquote(parts.username or ""), unquote(parts.password or ""))
        if folders:
            ftp.cwd("/".join(unquote(folder) for folder in folders.split("/")))
        ftp.voidcmd("TYPE I")  # some servers refuse SIZE in ASCII mode
        try:
            return ftp.size(unquote(name))
        except ftplib.error_perm as exc:
            if ftp_code(exc) in FTP_NOT_IMPLEMENTED:
                return None
            raise


def head_ok(url: str, *, timeout: float = 60.0) -> bool:
    """Whether ``url`` answers a HEAD request (redirects followed) with 200; a failed request is False."""
    requests = require("requests", extra="dgt", feature="checking that a server answers")
    try:
        response = requests.head(url, timeout=timeout, allow_redirects=True, headers={"User-Agent": USER_AGENT})
    except requests.RequestException:
        return False
    return bool(response.status_code == 200)


__all__ = [
    "BACKOFF_S",
    "CHECK_SECONDS",
    "FTP_LOGIN_REFUSED",
    "FTP_NOT_IMPLEMENTED",
    "JITTER_S",
    "MAX_RETRY_AFTER_S",
    "RETRY_CODES",
    "USER_AGENT",
    "backoff_seconds",
    "download_to",
    "ftp_code",
    "ftp_size",
    "head_ok",
    "retry_after_seconds",
    "wait_checked",
]
