"""``sfe config accounts``: the accounts of the LiDAR providers, one each, encrypted in the user profile (tool 0.2).

``list`` shows the state of each provider's account and makes no request;
``set`` saves one, the password taken from ``SFE_SECRET`` (as tool 0.2 passes
it to this command only) or from a hidden prompt; ``test`` runs the entry's
access test once and keeps its result beside the account; ``remove`` removes
one. No secret is printed, logged or written to ``--json-out``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from ..base.errors import ConfigError, DataError
from .common import JSON_OUT_OPTION, write_json_items, write_json_out
from .groups import accounts_app

if TYPE_CHECKING:
    from ..base.accounts import Accounts
    from ..catalog.providers import Provider

PROVIDER_ARGUMENT = typer.Argument(..., metavar="PROVIDER", help="provider id, e.g. pt-dgt (sfe data providers list)")


def _context() -> tuple[Accounts, list[Provider]]:
    """The accounts file (refused in the workspace) and the providers of the workspace."""
    from ..base.accounts import Accounts
    from ..base.settings import load_run_settings
    from ..catalog.providers import load_providers

    workspace = load_run_settings().workspace
    return Accounts(workspace=workspace), load_providers(workspace)


def _provider(providers: list[Provider], provider_id: str) -> Provider:
    from ..catalog.providers import find_provider

    return find_provider(providers, provider_id)


def _notes(accounts: Accounts) -> list[str]:
    for note in accounts.notes:
        typer.echo(f"note: {note}")
    return list(accounts.notes)


@accounts_app.command("list")
def list_accounts(json_out: Path | None = JSON_OUT_OPTION) -> None:
    """List the providers and the state of their accounts; no secret is shown and no request is made.

    A state is one of: no account needed, missing, saved but not tested,
    accepted, refused (with the HTTP code) or unreachable (with the error),
    with the date of the last test.
    """
    from ..catalog.account_check import provider_states

    accounts, providers = _context()
    rows = provider_states(providers, accounts)
    for row in rows:
        user = f"; user {row['user']}" if row["user"] else ""
        source = f"; from {row['source']}" if row["source"] else ""
        typer.echo(f"{row['provider']:20s} {row['text']}{user}{source}")
    needed = [row for row in rows if row["state"] != "not needed"]
    summary = [f"{len(needed)} of {len(rows)} providers need an account"]
    summary += [f"{row['provider']}: {row['text']}" for row in needed][:5]
    write_json_items(json_out, command="config accounts list", items=rows, summary=summary)


def _secret() -> str:
    """The password: from SFE_SECRET (then removed from this process's environment), else a hidden prompt."""
    from ..base.accounts import SECRET_ENV

    secret = os.environ.pop(SECRET_ENV, None)
    if secret:
        return secret
    if not sys.stdin.isatty():
        raise ConfigError(f"give the password in the environment variable {SECRET_ENV}, or run the command in a "
                          "terminal to be asked for it")
    entered = typer.prompt("Password", hide_input=True)
    return str(entered)


@accounts_app.command("set")
def set_account(
    provider_id: str = PROVIDER_ARGUMENT,
    user: str = typer.Option(..., "--user", help="the user name of the account"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Save the account of a provider in your user profile, the password encrypted for your Windows user.

    The password comes from the environment variable SFE_SECRET (tool 0.2
    sets it for this command only) or from a hidden prompt. It is never
    written in clear, printed or logged. Then test it: `sfe config accounts
    test PROVIDER`.
    """
    from ..catalog.account_check import account_id, needs_account

    accounts, providers = _context()
    provider = _provider(providers, provider_id)
    if not needs_account(provider):
        raise ConfigError(f"{provider.id} needs no account (its access is {provider.access['type']}): there is "
                          "nothing to save; `sfe config accounts test` checks that it answers")
    path = accounts.set(account_id(provider), user, _secret())
    lines = [f"saved the account of {provider.id} for {user.strip()} in {path}",
             f"the password is encrypted for this Windows user; test it with `sfe config accounts test {provider.id}`"]
    for line in lines:
        typer.echo(line)
    write_json_out(json_out, command="config accounts set", outputs={}, summary=lines)


@accounts_app.command("test")
def account_test(provider_id: str = PROVIDER_ARGUMENT, json_out: Path | None = JSON_OUT_OPTION) -> None:
    """Test the access of a provider with one request; nothing is downloaded.

    The request is the one its entry names: the login and a search for one
    item, one index request, one HEAD on a known tile, or a look into its
    folder. The result (accepted, refused or unreachable) is kept beside the
    account. Exit 2 when the account is missing, 3 when it is refused or the
    provider does not answer.
    """
    from ..catalog.account_check import account_id, check_access, needs_account

    accounts, providers = _context()
    provider = _provider(providers, provider_id)
    result = check_access(provider, accounts)
    if needs_account(provider) and result.result in ("accepted", "refused", "unreachable"):
        accounts.record(account_id(provider), result.result,
                        result.detail if result.result != "refused" else f"HTTP {result.code}" if result.code else "")
    notes = _notes(accounts)
    message = result.message(provider)
    if result.exit_code == 2:
        raise ConfigError(message)
    if result.exit_code:
        raise DataError(message)
    typer.echo(message)
    write_json_out(json_out, command="config accounts test", outputs={}, summary=[message], warnings=notes)


@accounts_app.command("remove")
def remove_account(provider_id: str = PROVIDER_ARGUMENT, json_out: Path | None = JSON_OUT_OPTION) -> None:
    """Remove the account of a provider from your user profile."""
    from ..base.settings import stored_credentials
    from ..catalog.account_check import account_id

    accounts, providers = _context()
    provider = _provider(providers, provider_id)
    removed = accounts.remove(account_id(provider))
    lines = [f"removed the account of {provider.id} from {accounts.path}" if removed
             else f"{accounts.path} held no account of {provider.id}"]
    legacy = provider.access.get("legacy")
    old = stored_credentials(str(legacy), environ=accounts.environ) if legacy else None
    warnings = [f"the old credentials file {old.source} still holds a password for {provider.id}: remove it there "
                "too"] if old is not None else []
    for line in [*lines, *(f"warning: {text}" for text in warnings)]:
        typer.echo(line)
    write_json_out(json_out, command="config accounts remove", outputs={}, summary=lines, warnings=warnings)


def account_rows(workspace: Path | None) -> list[Any]:
    """The rows of ``sfe config check`` for the providers that need an account: their state, no request."""
    from ..base.accounts import Accounts
    from ..base.machine import Row
    from ..catalog.account_check import needs_account, provider_states
    from ..catalog.providers import load_providers

    try:
        providers = [provider for provider in load_providers(workspace) if needs_account(provider)]
        rows = provider_states(providers, Accounts(workspace=workspace))
    except ConfigError as exc:
        return [Row("Accounts", "warning", str(exc), "correct the accounts file or SFE_ACCOUNTS (0.2 Manage Accounts)")]
    found = []
    for row in rows:
        name, signup = f"Account {row['provider']}", f" (sign up at {row['signup']})" if row["signup"] else ""
        user = f" for {row['user']}" if row["user"] else ""
        if row["state"] == "accepted":
            found.append(Row(name, "ok", f"{row['text']}{user}"))
        elif row["state"] == "missing":
            found.append(Row(name, "warning", "no account: tools that download from it stop",
                             f"run 0.2 Manage Accounts: Save and test{signup}"))
        elif row["state"] == "saved":
            found.append(Row(name, "warning", f"saved but not tested{user}", "run 0.2 Manage Accounts: Test"))
        else:
            found.append(Row(name, "warning", f"{row['text']}{user}",
                             "check the account and the network, then run 0.2 Manage Accounts: Test"))
    return found


__all__ = ["account_rows", "account_test", "list_accounts", "remove_account", "set_account"]
