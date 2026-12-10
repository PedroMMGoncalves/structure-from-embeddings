"""Whether a provider can be reached with its account (SPEC_v1 5.2, Test): one small request, no download.

The entry's ``access.test`` says which request:

- ``login-search``: the login of ``access.login`` (one of `LOGINS`) and a
  search for one item;
- ``index-query``: one index request (a STAC search of one item, or a HEAD on
  a tile list given by URL);
- ``head``: one HEAD on a known tile (the first of a list read offline), or on
  the list given by URL; on an FTP server, the login and one SIZE of the
  tile, with no transfer;
- ``folder``: the folder of a local entry can be read.

Results: ``accepted``, ``refused`` (with the HTTP code when there is one),
``unreachable`` (with the error class or the HTTP code), ``not needed`` (the
state of a provider without accounts) and ``missing`` (an account is needed
and none is set). Secrets are never printed. `session_for` gives the session
of a run: one login per provider and run, as the downloads of 5.1.4 need it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base.accounts import Account, Accounts
from ..base.errors import ConfigError, DataError
from .http import FTP_LOGIN_REFUSED, USER_AGENT, ftp_code, ftp_size
from .indexes import list_tiles, readable_offline, remote, request
from .providers import Provider

RESULTS = ("accepted", "refused", "unreachable", "not needed", "missing")
REFUSED_CODES = (401, 403, 407)
TIMEOUT_S = 30.0
EXIT_CODES = {"accepted": 0, "not needed": 0, "missing": 2, "refused": 3, "unreachable": 3}


class LoginRefused(Exception):
    """The provider answered and refused the account (``code``: its HTTP code when it gave one)."""

    def __init__(self, text: str, code: int | None = None) -> None:
        super().__init__(text)
        self.code = code


@dataclass(frozen=True)
class AccessResult:
    """The outcome of one access test: a result of `RESULTS`, what it rests on, and the HTTP code if any."""

    provider: str
    result: str
    detail: str = ""
    code: int | None = None

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.result]

    def message(self, provider: Provider) -> str:
        """The line a user reads (the errors of tool 0.2)."""
        signup = provider.access.get("signup")
        code = f" (HTTP {self.code})" if self.code else ""
        if self.result == "accepted":
            return f"{provider.id}: accepted ({self.detail})" if self.detail else f"{provider.id}: accepted"
        if self.result == "refused":
            what = "the login" if needs_account(provider) else "the request"
            fix = f": check the account at {signup}" if signup else ": check the account"
            return f"{provider.id} refused {what}{code}{fix}" + (f" ({self.detail})" if self.detail else "")
        if self.result == "unreachable":
            return f"{provider.id} did not answer: check the network or proxy ({self.detail})"
        if self.result == "missing":
            return f"No account for {provider.id}: run 0.2 Manage Accounts" + (f" (sign up at {signup})" if signup else "")
        return f"{provider.id}: no account needed"


def needs_account(provider: Provider) -> bool:
    return str(provider.access["type"]) == "account"


def account_id(provider: Provider) -> str:
    """The section of the accounts file a provider uses: ``access.account``, else its id."""
    return str(provider.access.get("account") or provider.id)


def provider_account(provider: Provider, accounts: Accounts) -> Account | None:
    """The account of a provider (an old table it names is imported at the first use)."""
    legacy = provider.access.get("legacy")
    return accounts.get(account_id(provider), legacy=str(legacy) if legacy else None)


def provider_states(providers: list[Provider], accounts: Accounts) -> list[dict[str, Any]]:
    """One row per provider: whether it needs an account, and the state of that account (never a secret)."""
    rows = []
    for provider in providers:
        row: dict[str, Any] = {"provider": provider.id, "access": provider.access["type"], "account": None,
                               "state": "not needed", "text": "no account needed", "user": None, "source": None,
                               "detail": "", "tested": None, "signup": provider.access.get("signup")}
        if needs_account(provider):
            legacy = provider.access.get("legacy")
            state = accounts.state(account_id(provider), legacy=str(legacy) if legacy else None)
            row.update(account=account_id(provider), state=state.state, text=state.text(), user=state.user,
                       source=state.source, detail=state.detail, tested=state.tested)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------- logins


def _dgt_cdd_login(session: Any, account: Account, provider: Provider, timeout: float) -> None:
    """The Keycloak login of the DGT Data Center and its search for one item (``DgtCddClient.authenticate``)."""
    from .dgt import DgtCredentials  # noqa: PLC0415
    from .dgt_client import DgtCddClient  # noqa: PLC0415

    try:
        DgtCddClient(session=session, timeout=timeout).authenticate(DgtCredentials(account.user, account.secret))
    except DataError as exc:
        if "check the credentials" in str(exc) or "not authorised" in str(exc):
            raise LoginRefused(str(exc)) from exc
        raise


# the login methods an entry may name in access.login: (session, account, provider, timeout) -> None, raising
# LoginRefused when the provider refuses the account
LOGINS: dict[str, Callable[[Any, Account, Provider, float], None]] = {"dgt-cdd": _dgt_cdd_login}
_SESSIONS: dict[str, Any] = {}


def new_session() -> Any:
    """A requests session with the package's User-Agent."""
    from ..base.optional import require  # noqa: PLC0415

    session = require("requests", extra="dgt", feature="requests to the LiDAR providers").Session()
    session.headers["User-Agent"] = USER_AGENT
    return session


def login(provider: Provider, account: Account, session: Any, *, timeout: float = TIMEOUT_S,
          logins: Mapping[str, Callable[[Any, Account, Provider, float], None]] | None = None) -> Any:
    """Log ``session`` in with the entry's login method; ConfigError for a method this version lacks."""
    method = str(provider.access.get("login") or "")
    found = (logins or LOGINS).get(method)
    if found is None:
        raise ConfigError(f"{provider.id}: no login method {method!r} in this version; the methods: "
                          f"{', '.join(sorted(logins or LOGINS))}")
    found(session, account, provider, timeout)
    return session


def session_for(provider: Provider, accounts: Accounts, *, fresh: bool = False,
                logins: Mapping[str, Callable[[Any, Account, Provider, float], None]] | None = None,
                make: Callable[[], Any] | None = None) -> Any:
    """The session of this run for a provider: logged in once per run when it needs an account.

    ``fresh`` logs in again (after the provider refused a request). The
    account is missing: ConfigError (exit 2) naming tool 0.2. Refused:
    DataError (exit 3) with the message of tool 0.2.
    """
    if provider.id in _SESSIONS:
        if not fresh:
            return _SESSIONS[provider.id]
        close = getattr(_SESSIONS.pop(provider.id), "close", None)
        if callable(close):
            close()
    session = (make or new_session)()
    if needs_account(provider):
        account = provider_account(provider, accounts)
        if account is None:
            raise ConfigError(AccessResult(provider.id, "missing").message(provider))
        try:
            login(provider, account, session, logins=logins)
        except LoginRefused as exc:
            raise DataError(AccessResult(provider.id, "refused", str(exc), exc.code).message(provider)) from exc
    _SESSIONS[provider.id] = session
    return session


def forget_sessions() -> None:
    """Close and forget the sessions of this run (the tests, or a new run in the same process)."""
    for session in _SESSIONS.values():
        close = getattr(session, "close", None)
        if callable(close):
            close()
    _SESSIONS.clear()


# ---------------------------------------------------------------------- tests


def known_url(provider: Provider) -> str | None:
    """What a ``head`` or ``index-query`` test asks for: the first tile of a list read offline, else the index URL."""
    survey = provider.survey()
    if survey.kind == "file" and readable_offline(survey):
        tiles = list_tiles(provider, survey) or []
        return tiles[0].source if tiles else None
    url = str(survey.index.get("url") or "")
    return url if remote(url) else None


def _classify(provider: Provider, exc: BaseException) -> AccessResult:
    code = getattr(exc, "status", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(exc, LoginRefused):
        return AccessResult(provider.id, "refused", str(exc), exc.code)
    if code in REFUSED_CODES:
        return AccessResult(provider.id, "refused", "", int(code))
    if code is not None:
        return AccessResult(provider.id, "unreachable", f"HTTP {code}", int(code))
    cause = exc.__cause__ if isinstance(exc, DataError) and exc.__cause__ is not None else exc
    return AccessResult(provider.id, "unreachable", type(cause).__name__)


def _ftp_head(provider: Provider, url: str, timeout: float) -> AccessResult:
    """The ``head`` of an ``ftp://`` tile: the login and one SIZE (`catalog.http.ftp_size`), no transfer.

    A 530 is a refused login; any other reply (550: no such file) or no
    answer is ``unreachable``, with the FTP code or the error class.
    """
    import ftplib  # noqa: PLC0415

    name = url.rsplit("/", 1)[-1]
    try:
        size = ftp_size(url, timeout=timeout)
    except ftplib.Error as exc:
        code = ftp_code(exc)
        if code == FTP_LOGIN_REFUSED:
            return AccessResult(provider.id, "refused", f"FTP {code} on {name}")
        return AccessResult(provider.id, "unreachable", f"FTP {code} on {name}" if code else type(exc).__name__)
    except (OSError, EOFError) as exc:
        return AccessResult(provider.id, "unreachable", type(exc).__name__)
    if size is None:
        return AccessResult(provider.id, "accepted", f"FTP login; the server gives no size of {name}")
    return AccessResult(provider.id, "accepted", f"FTP 213 on {name}")


def _head(provider: Provider, session: Any, url: str, timeout: float) -> AccessResult:
    if url.lower().startswith("ftp://"):  # requests has no FTP adapter
        return _ftp_head(provider, url, timeout)
    response = request(provider, lambda: session.head(url, allow_redirects=True, timeout=timeout),
                       f"{provider.id} HEAD {url}", sleep=lambda seconds: None)
    response.close()
    return AccessResult(provider.id, "accepted", f"HTTP {response.status_code} on {url.rsplit('/', 1)[-1]}")


def _index_query(provider: Provider, session: Any, timeout: float) -> AccessResult:
    survey = provider.survey()
    if survey.kind == "stac":
        body = {"limit": 1, "collections": [str(survey.index["collection"])]}
        search = str(survey.index["url"])
        response = request(provider, lambda: session.post(search, json=body, timeout=timeout),
                           f"{provider.id} STAC search", sleep=lambda seconds: None)
        response.close()
        return AccessResult(provider.id, "accepted", f"HTTP {response.status_code} on one search")
    known = known_url(provider)
    if known is None:
        return AccessResult(provider.id, "unreachable", f"no request for a {survey.kind} index in this version")
    return _head(provider, session, known, timeout)


def _folder(provider: Provider) -> AccessResult:
    folder = Path(provider.resolve(str(provider.survey().index.get("path") or "")))
    try:
        count = sum(1 for _entry in folder.iterdir())
    except OSError as exc:
        return AccessResult(provider.id, "unreachable", f"{type(exc).__name__}: {folder}")
    return AccessResult(provider.id, "accepted", f"the folder {folder} is readable ({count} entries)")


def check_access(provider: Provider, accounts: Accounts, *, session: Any = None, timeout: float = TIMEOUT_S,
                logins: Mapping[str, Callable[[Any, Account, Provider, float], None]] | None = None) -> AccessResult:
    """Run the entry's access test once (module docstring); with an account when the provider needs one."""
    kind = str(provider.access["test"])
    if kind == "folder":
        return _folder(provider)
    account = provider_account(provider, accounts) if needs_account(provider) else None
    if needs_account(provider) and account is None:
        return AccessResult(provider.id, "missing")
    client = session if session is not None else new_session()
    try:
        if kind == "login-search":
            assert account is not None
            login(provider, account, client, timeout=timeout, logins=logins)
            return AccessResult(provider.id, "accepted", "login and one search")
        if kind == "index-query":
            return _index_query(provider, client, timeout)
        url = known_url(provider)
        if url is None:
            return AccessResult(provider.id, "unreachable", "no known tile to ask for")
        return _head(provider, client, url, timeout)
    except (LoginRefused, DataError, OSError) as exc:
        return _classify(provider, exc)
    finally:
        if session is None:
            client.close()


__all__ = [
    "EXIT_CODES",
    "LOGINS",
    "RESULTS",
    "AccessResult",
    "LoginRefused",
    "account_id",
    "forget_sessions",
    "known_url",
    "login",
    "needs_account",
    "new_session",
    "provider_account",
    "provider_states",
    "check_access",
    "session_for",
]
