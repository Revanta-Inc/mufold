"""Sign-in to the Mu API: device login, stored sessions, and access tokens.

``MU_TOKEN`` (an API token, for CI and other unattended use) takes precedence over any stored session.
Sessions are stored per API URL in ``$XDG_CONFIG_HOME/mufold/credentials.json`` (mode 0600). Refresh tokens rotate
on every use and the server ends the whole session when an old one is replayed, so every read-refresh-write of that
file happens under an exclusive lock that parallel ``mufold`` processes share.
"""

import fcntl
import json
import os
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

__all__ = [
    "API_URL_ENV",
    "DEFAULT_API_URL",
    "TOKEN_ENV",
    "AuthError",
    "DeviceLogin",
    "Session",
    "access_token",
    "credentials_path",
    "forget_session",
    "resolve_api_url",
    "revoke_session",
    "save_session",
    "start_device_login",
    "token_from_env",
    "wait_for_device_login",
]

API_URL_ENV = "MU_API_URL"
DEFAULT_API_URL = "https://mu.revanta.bio"
TOKEN_ENV = "MU_TOKEN"
# Refresh this long before the access token expires, so a request never starts with a token about to lapse.
REFRESH_MARGIN_SECONDS = 60


class AuthError(RuntimeError):
    """A sign-in request failed, or a command needs a session that does not exist."""

    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class DeviceLogin:
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str
    expires_in: int
    interval: int


@dataclass(frozen=True, slots=True)
class Session:
    access_token: str
    refresh_token: str
    expires_at: float
    """Unix time at which ``access_token`` expires."""


def resolve_api_url(api_url: str | None = None) -> str:
    """Resolve an explicit API URL, ``MU_API_URL``, or the production default."""
    return (api_url or os.environ.get(API_URL_ENV) or DEFAULT_API_URL).rstrip("/")


def token_from_env() -> str | None:
    """Return ``MU_TOKEN`` when it is set to a non-empty value."""
    return os.environ.get(TOKEN_ENV, "").strip() or None


def credentials_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / "mufold" / "credentials.json"


def start_device_login(client: httpx.Client, api_url: str, client_name: str) -> DeviceLogin:
    """Start a device login; the user approves ``user_code`` at ``verification_uri_complete``."""
    data = _json(client.post(f"{api_url}/v1/auth/device", json={"client_name": client_name}))
    return DeviceLogin(
        device_code=data["device_code"],
        user_code=data["user_code"],
        verification_uri=data["verification_uri"],
        verification_uri_complete=data["verification_uri_complete"],
        expires_in=data["expires_in"],
        interval=data["interval"],
    )


def wait_for_device_login(client: httpx.Client, api_url: str, login: DeviceLogin) -> Session:
    """Poll until the login is approved; raise ``AuthError`` once it is denied or expires."""
    interval = login.interval
    while True:
        time.sleep(interval)
        response = client.post(f"{api_url}/v1/auth/device/token", json={"device_code": login.device_code})
        if response.is_success:
            return _session(response.json())
        error = _api_error(response)
        if error.code == "slow_down":
            interval += 5
        elif error.code != "authorization_pending":
            raise error


def save_session(api_url: str, session: Session) -> Session | None:
    """Store ``session`` for ``api_url`` and return the session it replaced."""
    with _locked_credentials() as path:
        sessions = _read(path)
        previous = sessions.get(api_url)
        sessions[api_url] = asdict(session)
        _write(path, sessions)
    return Session(**previous) if previous else None


def forget_session(api_url: str) -> Session | None:
    """Remove and return the stored session for ``api_url``."""
    with _locked_credentials() as path:
        sessions = _read(path)
        previous = sessions.pop(api_url, None)
        if previous:
            _write(path, sessions)
    return Session(**previous) if previous else None


def revoke_session(client: httpx.Client, api_url: str, session: Session) -> None:
    """End ``session`` on the server, including every refresh token rotated from it."""
    _json(client.post(f"{api_url}/v1/auth/revoke", json={"refresh_token": session.refresh_token}))


def access_token(client: httpx.Client, api_url: str) -> str:
    """Return ``MU_TOKEN``, or the stored session's access token for ``api_url``, refreshed when about to expire."""
    if token := token_from_env():
        return token
    with _locked_credentials() as path:
        sessions = _read(path)
        stored = sessions.get(api_url)
        if not stored:
            raise AuthError(f"Not logged in to {api_url}. Run `mufold login` or set {TOKEN_ENV}.", code="not_logged_in")
        session = Session(**stored)
        if session.expires_at - REFRESH_MARGIN_SECONDS > time.time():
            return session.access_token

        response = client.post(f"{api_url}/v1/auth/refresh", json={"refresh_token": session.refresh_token})
        if response.status_code == 401:
            # Revoked, replayed, or past the 90-day limit: the stored session can never be refreshed again.
            del sessions[api_url]
            _write(path, sessions)
            raise AuthError(f"Session for {api_url} has ended. Run `mufold login`.", code=_api_error(response).code)
        session = _session(_json(response))
        sessions[api_url] = asdict(session)
        _write(path, sessions)
        return session.access_token


def _session(data: dict[str, Any]) -> Session:
    return Session(
        access_token=data["access_token"],
        refresh_token=data["refresh_token"],
        expires_at=time.time() + data["expires_in"],
    )


def _json(response: httpx.Response) -> dict[str, Any]:
    if response.is_error:
        raise _api_error(response)
    return response.json()


def _api_error(response: httpx.Response) -> AuthError:
    """Convert the API's ``{error, body}`` error shape into an ``AuthError``."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return AuthError(str(payload.get("body") or payload["error"]), code=payload["error"])
    request = response.request
    return AuthError(f"{request.method} {request.url} failed with HTTP {response.status_code}.")


@contextmanager
def _locked_credentials() -> Generator[Path]:
    path = credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield path


def _read(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text()) if path.exists() else {}


def _write(path: Path, sessions: dict[str, dict[str, Any]]) -> None:
    # Write a private temporary file and rename it, so readers never see a partial file or one with wider permissions.
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump(sessions, file, indent=2)
    tmp.replace(path)
