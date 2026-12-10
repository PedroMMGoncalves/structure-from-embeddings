import io
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from structure_from_embeddings import __version__
from structure_from_embeddings.catalog import http
from structure_from_embeddings.catalog.dgt import DGT_HEADERS
from structure_from_embeddings.catalog.http import USER_AGENT, download_to

requests = pytest.importorskip("requests")


class _Response:
    def __init__(self, status: int, chunks: list[bytes], fail_after: int | None = None) -> None:
        self.status_code, self._chunks, self._fail_after = status, chunks, fail_after

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)

    def iter_content(self, chunk_size: int = 1):  # noqa: ARG002
        for i, chunk in enumerate(self._chunks):
            if self._fail_after is not None and i == self._fail_after:
                raise requests.ConnectionError("dropped")
            yield chunk

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _Session:
    def __init__(self, response: _Response) -> None:
        self.response, self.calls = response, []

    def get(self, url: str, **kwargs: Any) -> _Response:
        self.calls.append((url, kwargs))
        return self.response


def test_one_user_agent_names_the_package_version() -> None:
    assert USER_AGENT.startswith(f"structure-from-embeddings/{__version__} (research; ")


def test_dgt_headers_use_the_package_user_agent() -> None:
    assert DGT_HEADERS["User-Agent"] == USER_AGENT


def test_download_to_streams_through_a_part_file_with_the_user_agent(tmp_path: Path) -> None:
    session = _Session(_Response(200, [b"ab", b"cd"]))
    target = download_to("https://example.org/t.laz", tmp_path / "t.laz", timeout=5.0, session=session)
    assert target.read_bytes() == b"abcd" and not (tmp_path / "t.laz.part").exists()
    (url, kwargs), = session.calls
    assert url == "https://example.org/t.laz"
    assert kwargs["headers"] == {"User-Agent": USER_AGENT} and kwargs["stream"] and kwargs["timeout"] == 5.0


@pytest.mark.parametrize("response", [_Response(404, []), _Response(204, [b"ab"]),
                                      _Response(200, [b"ab", b"cd"], fail_after=1)],
                         ids=["refused", "not-whole", "dropped"])
def test_a_failed_download_leaves_neither_the_file_nor_its_part(tmp_path: Path, response: _Response) -> None:
    with pytest.raises(requests.RequestException):
        download_to("https://example.org/t.laz", tmp_path / "t.laz", session=_Session(response))
    assert list(tmp_path.iterdir()) == []


def test_download_to_fetches_ftp_with_urllib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str, timeout: float) -> io.BytesIO:
        if "missing" in url:
            raise urllib.error.URLError("no such file")
        return io.BytesIO(b"laz")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert download_to("ftp://example.org/a.laz", tmp_path / "a.laz").read_bytes() == b"laz"
    with pytest.raises(OSError, match="no such file"):
        download_to("ftp://example.org/missing.laz", tmp_path / "missing.laz")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.laz"]


def test_head_ok_is_true_only_for_a_200_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def head(url: str, **kwargs: Any) -> Any:
        assert kwargs["headers"] == {"User-Agent": USER_AGENT} and kwargs["allow_redirects"]
        if "down" in url:
            raise requests.ConnectionError("down")
        return _Response(403 if "refused" in url else 200, [])

    monkeypatch.setattr(requests, "head", head)
    assert http.head_ok("https://example.org/a/t.laz")
    assert not http.head_ok("https://example.org/refused/t.laz")
    assert not http.head_ok("https://example.org/down/t.laz")


def test_a_wait_is_cut_in_checked_slices_only_when_a_check_is_given() -> None:
    from structure_from_embeddings.base.errors import Cancelled

    slept: list[float] = []
    assert http.wait_checked(12.0, slept.append) and slept == [12.0]  # nothing to check: one sleep
    slept.clear()
    assert http.wait_checked(12.0, slept.append, check=lambda: None) and slept == [5.0, 5.0, 2.0]
    slept.clear()
    assert not http.wait_checked(12.0, slept.append, halted=lambda: len(slept) == 2) and slept == [5.0, 5.0]

    def check() -> None:
        if slept:
            raise Cancelled("cancelled")

    slept.clear()
    with pytest.raises(Cancelled):
        http.wait_checked(600.0, slept.append, check=check)
    assert slept == [5.0]
