from pathlib import Path

from structure_from_embeddings.catalog.dgt import DgtCredentials
from structure_from_embeddings.catalog.dgt_client import (
    DgtCddClient,
    asset_extension,
    divide_bbox,
    latest_versions,
    looks_like_asset,
    parse_login_form,
    parse_storage_error,
)


class FakeResponse:
    def __init__(self, *, status_code=200, headers=None, body=b"", payload=None, url="https://cdd"):
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body
        self._payload = payload or {}
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1024):
        if self._body:
            yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


class FakeSession:
    def __init__(self, *, features=None, get_response=None):
        self.headers = {}
        self.features = features or []
        self.get_response = get_response
        self.posts = []

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return FakeResponse(payload={"features": self.features})

    def get(self, url, stream=False, timeout=None):
        assert self.get_response is not None
        return self.get_response(url)


def test_credentials_repr_hides_password() -> None:
    creds = DgtCredentials("user@example.org", "secret-value")
    assert creds.username == "user@example.org"
    assert creds.password == "secret-value"
    assert "secret-value" not in repr(creds)


def test_asset_extension_and_signature() -> None:
    assert asset_extension("image/tiff; application=geotiff") == ".tif"
    assert asset_extension("image/tiff; application=geotiff; profile=cloud-optimized") == ".tif"
    assert asset_extension("application/vnd.laszip") == ".laz"
    assert asset_extension(None) == ".bin"
    assert looks_like_asset(b"II*\x00rest")
    assert looks_like_asset(b"LASFrest")
    assert not looks_like_asset(b"<html>")


def test_divide_bbox_small_and_large() -> None:
    small = (0.0, 0.0, 0.1, 0.1)
    assert divide_bbox(small) == [small]
    large = (-9.0, 37.0, -6.0, 42.0)
    chunks = divide_bbox(large, max_km2=100.0)
    assert len(chunks) > 1
    assert all(chunk[0] >= large[0] and chunk[2] <= large[2] for chunk in chunks)


def test_latest_versions() -> None:
    kept, dropped = latest_versions(["a", "a_v01", "a_v02", "b_v03"])
    assert kept == ["a_v02", "b_v03"]
    assert dropped == ["a", "a_v01"]


def test_parse_login_form() -> None:
    html = (
        '<form id="kc-form-login" action="/realms/x/login-actions/authenticate">'
        '<input type="hidden" name="session_code" value="abc">'
        '<input name="username"><input name="password"></form>'
    )
    action, fields = parse_login_form(html)
    assert action == "/realms/x/login-actions/authenticate"
    assert fields == {"session_code": "abc"}


def test_parse_storage_error() -> None:
    code, key = parse_storage_error(b"<Error><Code>NoSuchKey</Code><Key>a/b.tif</Key></Error>")
    assert (code, key) == ("NoSuchKey", "a/b.tif")
    assert parse_storage_error(b"not xml") == (None, None)


def test_collect_assets_keyed_by_output() -> None:
    features = [
        {
            "id": "tile1",
            "collection": "MDT-2m",
            "links": [{"rel": "self", "href": "https://cdd/x/tile1"}],
            "assets": {
                "data": {"href": "https://storage/tile1.tif", "type": "image/tiff"},
                "alternate": {"href": "https://storage/tile1.tif", "type": "image/tiff"},
            },
        }
    ]
    session = FakeSession(features=features)
    client = DgtCddClient(session=session)
    assets = client.collect_assets((0.0, 0.0, 0.1, 0.1), ["MDT-2m"], latest_only=False)
    assert assets == {("MDT-2m", "tile1", ".tif"): ["https://storage/tile1.tif"]}


def test_download_assets_ok_skip_and_missing(tmp_path: Path) -> None:
    tiff = b"II*\x00" + b"payload"
    session = FakeSession(
        get_response=lambda _url: FakeResponse(
            status_code=200, headers={"Content-Type": "image/tiff"}, body=tiff
        )
    )
    client = DgtCddClient(session=session)
    result = client.download_assets(
        {("MDT-2m", "tile1", ".tif"): ["https://storage/tile1.tif"]}, tmp_path
    )
    assert result.ok == 1
    assert (tmp_path / "MDT-2m" / "tile1.tif").read_bytes() == tiff

    second = client.download_assets(
        {("MDT-2m", "tile1", ".tif"): ["https://storage/tile1.tif"]}, tmp_path
    )
    assert second.skipped == 1

    missing_body = b"<Error><Code>NoSuchKey</Code><Key>missing.tif</Key></Error>"
    missing_session = FakeSession(
        get_response=lambda _url: FakeResponse(status_code=404, body=missing_body)
    )
    missing = DgtCddClient(session=missing_session).download_assets(
        {("MDT-2m", "missing", ".tif"): ["https://storage/missing.tif"]}, tmp_path
    )
    assert missing.failed == 1
    assert missing.missing == 1


def test_download_rejects_html_as_tile(tmp_path: Path) -> None:
    session = FakeSession(
        get_response=lambda _url: FakeResponse(
            status_code=200, headers={"Content-Type": "text/html"}, body=b"<html>login</html>"
        )
    )
    slept: list[float] = []  # the retry pauses, recorded instead of waited for
    result = DgtCddClient(session=session, sleep=slept.append).download_assets(
        {("MDT-2m", "bad", ".tif"): ["https://storage/bad.tif"]}, tmp_path
    )
    assert slept  # the download was retried before it failed
    assert result.failed == 1
    assert not (tmp_path / "MDT-2m" / "bad.tif").exists()


def test_a_refused_download_logs_in_again_once_and_then_succeeds(tmp_path: Path) -> None:
    tiff = b"II*\x00" + b"payload"
    answers = iter([FakeResponse(status_code=401),
                    FakeResponse(status_code=200, headers={"Content-Type": "image/tiff"}, body=tiff)])
    client = DgtCddClient(session=FakeSession(get_response=lambda _url: next(answers)), sleep=lambda _s: None)
    client._credentials = DgtCredentials("user", "secret")  # as after a first login
    logins: list[DgtCredentials] = []
    client.authenticate = lambda credentials=None: logins.append(credentials) or True  # type: ignore[method-assign]
    result = client.download_assets({("MDT-2m", "tile1", ".tif"): ["https://storage/tile1.tif"]}, tmp_path)
    assert result.ok == 1 and len(logins) == 1
    assert (tmp_path / "MDT-2m" / "tile1.tif").read_bytes() == tiff


class BrokenResponse(FakeResponse):
    """A tile whose transfer drops after its first block."""

    def iter_content(self, chunk_size=1024):
        yield b"II*\x00" + b"first block"
        raise ConnectionError("connection reset")


def test_a_transfer_that_drops_leaves_neither_a_tile_nor_a_part_file(tmp_path: Path) -> None:
    session = FakeSession(get_response=lambda _url: BrokenResponse(status_code=200,
                                                                   headers={"Content-Type": "image/tiff"}))
    result = DgtCddClient(session=session, sleep=lambda _s: None).download_assets(
        {("MDT-2m", "tile1", ".tif"): ["https://storage/tile1.tif"]}, tmp_path
    )
    assert result.failed == 1 and result.failed_tiles == ["tile1.tif"]
    assert list((tmp_path / "MDT-2m").iterdir()) == []


def test_a_missing_object_is_in_the_failed_list_with_its_key(tmp_path: Path) -> None:
    body = b"<Error><Code>NoSuchKey</Code><Key>MDT-2m/missing.tif</Key></Error>"
    features = [{"id": "missing", "collection": "MDT-2m",
                 "assets": {"data": {"href": "https://storage/missing.tif", "type": "image/tiff"}}}]
    session = FakeSession(features=features, get_response=lambda _url: FakeResponse(status_code=403, body=body))
    result = DgtCddClient(session=session).download((0.0, 0.0, 0.01, 0.01), ["MDT-2m"], tmp_path, area_name="a")
    assert result.missing == 1
    assert (tmp_path / "a_failed.txt").read_text(encoding="utf-8") == "missing.tif (NoSuchKey MDT-2m/missing.tif)\n"
