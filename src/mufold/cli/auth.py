"""``mufold login``, ``mufold logout``, and ``mufold whoami``."""

import contextlib
import os
import socket
import sys
import webbrowser
from urllib.parse import urlsplit

import httpx
from rich.console import Console
from rich.markup import escape

from mufold.auth import (
    TOKEN_ENV,
    AuthError,
    access_token,
    forget_session,
    resolve_api_url,
    revoke_session,
    save_session,
    start_device_login,
    token_from_env,
    wait_for_device_login,
)

__all__ = ["run_login", "run_logout", "run_whoami"]


def run_login(api_url: str | None, *, open_browser: bool, console: Console) -> None:
    url = resolve_api_url(api_url)
    with _client() as client:
        login = start_device_login(client, url, f"mufold on {socket.gethostname()}"[:128])
        opened = open_browser and _open_browser(login.verification_uri_complete)
        console.print(
            f"{'Opened' if opened else 'Open'} [bold]{login.verification_uri_complete}[/] "
            f"and check that it shows the code [bold]{login.user_code}[/].",
            highlight=False,
            soft_wrap=True,
        )
        console.print("Waiting for approval… (Ctrl-C to cancel)", highlight=False)
        session = wait_for_device_login(client, url, login)
        previous = save_session(url, session)
        if previous:
            # Best effort: an unreachable server only leaves the old session to expire on its own.
            with contextlib.suppress(httpx.HTTPError, AuthError):
                revoke_session(client, url, previous)
        _print_profile(client, url, session.access_token, console)
    if token_from_env():
        console.print(f"[yellow]{TOKEN_ENV} is set and takes precedence over this login.[/]", highlight=False)


def run_logout(api_url: str | None, *, console: Console) -> None:
    url = resolve_api_url(api_url)
    if token_from_env():
        console.print(f"[yellow]{TOKEN_ENV} is set; unset it to stop using its API token.[/]", highlight=False)
    session = forget_session(url)
    if session is None:
        console.print(f"Not logged in to {_host(url)}.", highlight=False)
        return
    with _client() as client:
        try:
            revoke_session(client, url, session)
        except (httpx.HTTPError, AuthError) as exc:
            console.print(
                f"[yellow]Removed local credentials, but the session could not be revoked:[/] {escape(str(exc))}",
                highlight=False,
            )
            return
    console.print(f"Logged out of {_host(url)}.", highlight=False)


def run_whoami(api_url: str | None, *, console: Console) -> None:
    url = resolve_api_url(api_url)
    with _client() as client:
        _print_profile(client, url, access_token(client, url), console)
    if token_from_env():
        console.print(f"Using the API token from {TOKEN_ENV}.", highlight=False)


def _print_profile(client: httpx.Client, url: str, token: str, console: Console) -> None:
    response = client.get(f"{url}/v1/me", headers={"Authorization": f"Bearer {token}"})
    if response.status_code == 401 and token == token_from_env():
        raise AuthError(
            f"{_host(url)} rejected the API token in {TOKEN_ENV}; it may be revoked, expired, or for another server."
        )
    response.raise_for_status()
    profile = response.json()
    user = profile.get("email") or f"@{profile['handle']}"
    organization = profile.get("organization_display_name") or profile["organization_id"]
    console.print(f"Logged in to {_host(url)} as [bold]{user}[/] in {organization}.", highlight=False)


def _client() -> httpx.Client:
    return httpx.Client(timeout=30.0)


def _host(url: str) -> str:
    return urlsplit(url).netloc or url


def _open_browser(url: str) -> bool:
    # Over SSH a browser would open on the remote machine, and without a display Python falls back to a
    # terminal browser that takes over the terminal; the printed link works in both cases.
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    if sys.platform != "darwin" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        return webbrowser.open(url)
    except webbrowser.Error:
        return False
