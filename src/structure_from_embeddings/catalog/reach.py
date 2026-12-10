"""Whether the network reaches each embedding source and provider index: one small request each (``--online``).

A request that gets any HTTP answer below 400 is ``ok``; an HTTP error or
no answer at all is a ``warning`` with the code or the error class, so that
a proxy or an inspecting firewall shows up before a long run (O14 of the
specification). Nothing is downloaded beyond the first answer. An answer
without a status (an FTP answer through urllib) counts as an answer, and an
``ftp://`` index is asked with its login and one SIZE, which opens no
transfer.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import quote

from .. import __version__

PROBE_TIMEOUT_S = 15.0
PROBE_AGENT = f"structure-from-embeddings/{__version__}"


def embedding_endpoints() -> list[tuple[str, str | None]]:
    """``(source, url)`` of each embedding source; the url is None when its reader is not installed."""
    from .alphaearth import DEFAULT_BASE_URI  # noqa: PLC0415

    bucket, _, prefix = DEFAULT_BASE_URI.split("://", 1)[1].partition("/")
    alphaearth = (f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?maxResults=1"
                  f"&prefix={quote(prefix.rstrip('/') + '/', safe='')}")
    try:
        from geotessera.registry import TESSERA_MIRROR_URL  # noqa: PLC0415

        tessera: str | None = str(TESSERA_MIRROR_URL)
    except Exception:  # noqa: BLE001 - geotessera absent or changed: no request
        tessera = None
    return [("AlphaEarth", alphaearth), ("TESSERA", tessera)]


def reach(url: str, *, timeout: float = PROBE_TIMEOUT_S, opener: Callable[..., Any] | None = None) -> tuple[str, str]:
    """``(state, text)`` of one GET on ``url``: ``ok`` with the code and time, or ``warning`` with what failed."""
    request = urllib.request.Request(url, headers={"User-Agent": PROBE_AGENT})
    open_url = opener or urllib.request.urlopen
    started = time.monotonic()
    try:
        with open_url(request, timeout=timeout) as response:
            code = _status(response)
    except urllib.error.HTTPError as exc:
        return "warning", f"answered HTTP {exc.code}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return "warning", f"unreachable ({type(reason).__name__}: {reason})"
    seconds = time.monotonic() - started
    if code >= 400:
        return "warning", f"answered HTTP {code}"
    return "ok", f"HTTP {code} in {seconds:.1f} s"


REACHED_CODES = (401, 403, 405)  # answers of a server that is reached but wants an account or another method


def provider_endpoints(providers: Iterable[Any]) -> list[tuple[str, str | None]]:
    """``(provider id, url)`` of the index of each provider that is not local: what one probe asks for.

    The URL of its index (a STAC search, a list given by URL) or the first
    tile of its shipped list; None when there is nothing to ask for.
    """
    from .account_check import known_url  # noqa: PLC0415

    return [(provider.id, known_url(provider)) for provider in providers if not provider.local]


def _status(response: Any) -> int:
    """The HTTP status of an answer; 200 for one that has none (urllib's FTP answers carry no status)."""
    status = getattr(response, "status", None)
    return 200 if status is None else int(status)


def _probe_ftp(url: str, timeout: float) -> tuple[str, str]:
    """``(state, text)`` of the login and one SIZE on an ``ftp://`` URL; a 530 is a server reached."""
    import ftplib  # noqa: PLC0415

    from .http import FTP_LOGIN_REFUSED, ftp_code, ftp_size  # noqa: PLC0415

    started = time.monotonic()
    try:
        size = ftp_size(url, timeout=timeout)
    except ftplib.Error as exc:
        code = ftp_code(exc)
        if code == FTP_LOGIN_REFUSED:
            return "ok", f"FTP {code} in {time.monotonic() - started:.1f} s (reached; it asks for an account)"
        return "warning", f"answered FTP {code}" if code else f"unreachable ({type(exc).__name__})"
    except (OSError, EOFError) as exc:
        return "warning", f"unreachable ({type(exc).__name__}: {exc})"
    reply = "FTP 213" if size is not None else "FTP login"
    return "ok", f"{reply} in {time.monotonic() - started:.1f} s"


def probe(url: str, *, timeout: float = PROBE_TIMEOUT_S, opener: Callable[..., Any] | None = None) -> tuple[str, str]:
    """``(state, text)`` of one HEAD on ``url``: ``ok`` when the server answers (also 401, 403 or 405), else a warning.

    A provider index answers HEAD with no body. A proxy that wants its own
    login (407) is a warning. An ``ftp://`` URL gets its login and one SIZE
    instead (a 550, no such file, is a warning).
    """
    if url.lower().startswith("ftp://"):
        return _probe_ftp(url, timeout)
    request = urllib.request.Request(url, headers={"User-Agent": PROBE_AGENT}, method="HEAD")
    open_url = opener or urllib.request.urlopen
    started = time.monotonic()
    try:
        with open_url(request, timeout=timeout) as response:
            code = _status(response)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        exc.close()
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return "warning", f"unreachable ({type(reason).__name__}: {reason})"
    seconds = time.monotonic() - started
    if code < 400 or code in REACHED_CODES:
        reached = " (reached; it asks for an account or another request)" if code >= 400 else ""
        return "ok", f"HTTP {code} in {seconds:.1f} s{reached}"
    return "warning", f"answered HTTP {code}"


__all__ = ["PROBE_AGENT", "PROBE_TIMEOUT_S", "REACHED_CODES", "embedding_endpoints", "probe", "provider_endpoints",
           "reach"]
