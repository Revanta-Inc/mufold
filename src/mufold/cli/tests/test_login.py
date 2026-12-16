import json
import stat
from pathlib import Path

import httpx
import pytest

import mufold.cli.auth as cli_auth
from mufold.auth import AuthError, access_token
from mufold.cli import main

API = "https://mu.test"


def _tokens(access: str, refresh: str) -> dict[str, object]:
    return {"access_token": access, "token_type": "Bearer", "expires_in": 3600, "refresh_token": refresh}


def _credentials(config: Path) -> dict[str, dict[str, object]]:
    return json.loads((config / "mufold" / "credentials.json").read_text())


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.delenv("MU_TOKEN", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("MU_API_URL", API)
    return tmp_path


def test_login_refreshes_under_the_stored_session_and_logout_revokes_it(monkeypatch, config: Path):
    sleeps: list[float] = []
    monkeypatch.setattr("mufold.auth.time.sleep", sleeps.append)
    polls = iter(
        [
            httpx.Response(400, json={"error": "authorization_pending", "body": "Waiting."}),
            httpx.Response(400, json={"error": "slow_down", "body": "Slow down."}),
            httpx.Response(200, json=_tokens("at1", "rt1")),
        ]
    )
    calls: list[tuple[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/me":
            calls.append(("/v1/me", request.headers["Authorization"]))
            return httpx.Response(200, json={"handle": "ada", "organization_id": "org_1", "role": "owner"})
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == "/v1/auth/device":
            return httpx.Response(
                200,
                json={
                    "device_code": "mu_dc_1",
                    "user_code": "WDJB-MJHT",
                    "verification_uri": f"{API}/device",
                    "verification_uri_complete": f"{API}/device?code=WDJB-MJHT",
                    "expires_in": 600,
                    "interval": 5,
                },
            )
        if request.url.path == "/v1/auth/device/token":
            return next(polls)
        if request.url.path == "/v1/auth/refresh":
            return httpx.Response(200, json=_tokens("at2", "rt2"))
        return httpx.Response(200, json={"revoked": True})

    monkeypatch.setattr(cli_auth, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle)))

    assert main(["login", "--no-browser"]) == 0
    assert sleeps == [5, 5, 10]
    assert stat.S_IMODE((config / "mufold" / "credentials.json").stat().st_mode) == 0o600
    assert calls[-1] == ("/v1/me", "Bearer at1")

    # An expired access token is refreshed once and the rotated refresh token replaces the stored one.
    stored = _credentials(config)
    stored[API]["expires_at"] = 0
    (config / "mufold" / "credentials.json").write_text(json.dumps(stored))
    calls.clear()
    assert main(["whoami"]) == 0
    assert calls == [("/v1/auth/refresh", {"refresh_token": "rt1"}), ("/v1/me", "Bearer at2")]
    assert _credentials(config)[API]["refresh_token"] == "rt2"

    calls.clear()
    assert main(["logout"]) == 0
    assert calls == [("/v1/auth/revoke", {"refresh_token": "rt2"})]
    assert _credentials(config) == {}


def test_mu_token_takes_precedence_over_the_stored_session(monkeypatch, config: Path):
    stored = {API: {"access_token": "at1", "refresh_token": "rt1", "expires_at": 0}}
    (config / "mufold").mkdir()
    (config / "mufold" / "credentials.json").write_text(json.dumps(stored))
    monkeypatch.setenv("MU_TOKEN", " mu_at_ci\n")
    headers: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/me", "an API token is used as is, never refreshed"
        headers.append(request.headers["Authorization"])
        return httpx.Response(200, json={"handle": "ci-bot", "organization_id": "org_1", "role": "member"})

    monkeypatch.setattr(cli_auth, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle)))

    assert main(["whoami"]) == 0
    assert headers == ["Bearer mu_at_ci"]
    assert _credentials(config) == stored


def test_refused_refresh_forgets_the_session(config: Path):
    (config / "mufold").mkdir()
    (config / "mufold" / "credentials.json").write_text(
        json.dumps({API: {"access_token": "at1", "refresh_token": "rt1", "expires_at": 0}})
    )
    refused = httpx.MockTransport(lambda _: httpx.Response(401, json={"error": "invalid_refresh_token", "body": "No."}))

    with httpx.Client(transport=refused) as client, pytest.raises(AuthError, match="mufold login"):
        access_token(client, API)
    assert _credentials(config) == {}
