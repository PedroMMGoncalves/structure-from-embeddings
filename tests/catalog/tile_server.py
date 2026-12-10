"""A tile server on 127.0.0.1 for the download tests: each path names how it answers; every request is kept.

``/<behaviour>/<name>`` serves the bytes of ``files[name]``: ``full`` (with
ranges), ``ranged`` (ranges; the first transfer drops half way), ``plain``
(no ranges; the first transfer drops half way), ``cut`` (the first transfer is
a whole transfer of half the file), ``busy`` (429 first, with the Retry-After
of ``retry_after``, 3 s unless set), ``slow`` (0.3 s per transfer),
``once`` (an address used once, as the DGT search gives them: ``?token=..``
names the address; its first transfer drops half way, with ranges, and any
later request of the same address is refused with 403) and ``missing``
(404).
"""

from __future__ import annotations

import http.server
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager


class TileServer(http.server.ThreadingHTTPServer):
    """Serves ``/<behaviour>/<name>`` with the bytes of ``files[name]``; records every request."""

    daemon_threads = True

    def __init__(self, files: dict[str, bytes]) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files = files
        self.requests: list[tuple[str, str | None]] = []
        self.counts: dict[str, int] = {}
        self.active = self.peak = 0
        self.retry_after = "3"  # the Retry-After of the first answer of ``busy``
        self.lock = threading.Lock()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/{path}"


class _Handler(http.server.BaseHTTPRequestHandler):
    server: TileServer

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802 - the http.server name
        behaviour, _, name = self.path.strip("/").partition("?")[0].partition("/")
        server = self.server
        with server.lock:
            server.requests.append((self.path, self.headers.get("Range")))
            count = server.counts[self.path] = server.counts.get(self.path, 0) + 1
            server.active += 1
            server.peak = max(server.peak, server.active)
        try:
            self._answer(behaviour, server.files.get(name, b""), count)
        finally:
            with server.lock:
                server.active -= 1

    def _answer(self, behaviour: str, body: bytes, count: int) -> None:
        if behaviour == "missing":
            return self._status(404)
        if behaviour == "once" and count > 1:
            return self._status(403)
        if behaviour == "busy" and count == 1:
            return self._status(429, {"Retry-After": self.server.retry_after})
        if behaviour == "slow":
            time.sleep(0.3)
        start = 0
        wanted = self.headers.get("Range")
        ranges = behaviour in ("ranged", "busy", "slow", "full", "once")
        if ranges and wanted and wanted.startswith("bytes="):
            start = int(wanted[len("bytes="):].split("-", 1)[0])
        if behaviour == "cut" and count == 1:
            body = body[: len(body) // 2]  # a whole transfer of a truncated file
        self.send_response(206 if start else 200)
        if ranges:
            self.send_header("Accept-Ranges", "bytes")
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        self.send_header("Content-Length", str(len(body) - start))
        self.send_header("ETag", '"v1"')
        self.end_headers()
        if behaviour in ("ranged", "plain") and count == 1 or behaviour == "once" and not start:
            self.wfile.write(body[: len(body) // 2])  # the connection drops half way
            self.wfile.flush()
            self.close_connection = True
            return None
        self.wfile.write(body[start:])
        return None

    def _status(self, code: int, headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", "0")
        self.end_headers()


@contextmanager
def serving(files: dict[str, bytes]) -> Iterator[TileServer]:
    """A running TileServer, shut down at the end."""
    served = TileServer(files)
    thread = threading.Thread(target=served.serve_forever, daemon=True)
    thread.start()
    try:
        yield served
    finally:
        served.shutdown()
        served.server_close()
        thread.join(timeout=5)
