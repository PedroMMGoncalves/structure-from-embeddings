"""An FTP server on 127.0.0.1 for the tests of ftp:// tiles: anonymous login, passive transfers, every command kept.

Built on ``socketserver`` of the standard library; it speaks the commands that ``ftplib`` and urllib's FTP
handler send (USER, PASS, TYPE, PWD, CWD, PASV, SIZE, RETR, NOOP, QUIT). ``/<behaviour>/<name>`` is the file
``files[name]``: ``full`` serves it whole, ``drop`` resets the data connection half way through its first
transfer (the client's read raises), and a name that is not in ``files`` is 550, as a missing file on a real
server. ``refused`` turns every login down with 530.
"""

from __future__ import annotations

import socket
import socketserver
import struct
import threading
from collections.abc import Iterator
from contextlib import contextmanager

BEHAVIOURS = ("full", "drop")


class FtpServer(socketserver.ThreadingTCPServer):
    """Serves ``files`` under ``/<behaviour>/``; ``commands`` and ``retrieved`` (RETR per path) record the clients."""

    daemon_threads = True

    def __init__(self, files: dict[str, bytes]) -> None:
        super().__init__(("127.0.0.1", 0), _Session)
        self.files = files
        self.commands: list[str] = []
        self.retrieved: dict[str, int] = {}
        self.refused = False
        self.lock = threading.Lock()

    def url(self, path: str) -> str:
        return f"ftp://127.0.0.1:{self.server_address[1]}/{path}"


class _Session(socketserver.StreamRequestHandler):
    server: FtpServer

    def setup(self) -> None:
        super().setup()
        self.folder = "/"
        self.listener: socket.socket | None = None

    def _reply(self, text: str) -> None:
        self.wfile.write((text + "\r\n").encode("ascii"))
        self.wfile.flush()

    def _path(self, argument: str) -> str:
        path = argument if argument.startswith("/") else self.folder.rstrip("/") + "/" + argument
        return "/" + "/".join(part for part in path.split("/") if part and part != ".")

    def _file(self, argument: str) -> tuple[str, bytes | None]:
        path = self._path(argument)
        behaviour, _, name = path.strip("/").partition("/")
        return path, self.server.files.get(name) if behaviour in BEHAVIOURS else None

    def handle(self) -> None:
        self._reply("220 test FTP server")
        while True:
            line = self.rfile.readline()
            if not line:
                return
            command, _, argument = line.decode("ascii").strip().partition(" ")
            command = command.upper()
            with self.server.lock:
                self.server.commands.append("PASS ***" if command == "PASS" else f"{command} {argument}".strip())
            answer = getattr(self, f"_do_{command.lower()}", None)
            if answer is None:
                self._reply("502 command not implemented")
            elif answer(argument) is False:
                return

    def _do_user(self, argument: str) -> None:
        self._reply("331 password please")

    def _do_pass(self, argument: str) -> None:
        self._reply("530 login incorrect" if self.server.refused else "230 logged in")

    def _do_type(self, argument: str) -> None:
        self._reply("200 type set")

    def _do_noop(self, argument: str) -> None:
        self._reply("200 ok")

    def _do_pwd(self, argument: str) -> None:
        self._reply(f'257 "{self.folder}"')

    def _do_cwd(self, argument: str) -> None:
        path = self._path(argument)
        if path == "/" or path.strip("/") in BEHAVIOURS:
            self.folder = path
            self._reply("250 folder changed")
        else:
            self._reply("550 no such folder")

    def _do_pasv(self, argument: str) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.listener.settimeout(10.0)
        port = self.listener.getsockname()[1]
        self._reply(f"227 Entering Passive Mode (127,0,0,1,{port // 256},{port % 256})")

    def _do_size(self, argument: str) -> None:
        _path, body = self._file(argument)
        self._reply("550 no such file" if body is None else f"213 {len(body)}")

    def _do_retr(self, argument: str) -> None:
        path, body = self._file(argument)
        listener, self.listener = self.listener, None
        if listener is None:
            self._reply("425 use PASV first")
            return
        with listener:
            if body is None:
                self._reply("550 no such file")
                return
            with self.server.lock:
                count = self.server.retrieved[path] = self.server.retrieved.get(path, 0) + 1
            data, _address = listener.accept()
        self._reply(f"150 Opening BINARY mode data connection for {path} ({len(body)} bytes)")
        try:
            if path.startswith("/drop/") and count == 1:
                data.sendall(body[: len(body) // 2])
                data.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # a reset, not an end
                data.close()
                self._reply("426 connection reset; transfer aborted")
                return
            data.sendall(body)
        except OSError:  # the client stopped reading and closed its end
            data.close()
            self._reply("426 transfer aborted")
            return
        data.close()
        self._reply("226 transfer complete")

    def _do_quit(self, argument: str) -> bool:
        self._reply("221 goodbye")
        return False


@contextmanager
def serving_ftp(files: dict[str, bytes]) -> Iterator[FtpServer]:
    """A running FtpServer, shut down at the end."""
    served = FtpServer(files)
    thread = threading.Thread(target=served.serve_forever, daemon=True)
    thread.start()
    try:
        yield served
    finally:
        served.shutdown()
        served.server_close()
        thread.join(timeout=5)
