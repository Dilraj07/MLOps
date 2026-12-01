"""
End-to-end tests for GitHub OAuth 2.0 (Authorization Code + PKCE), stateless HS256 JWT
session handling, proxy-aware cookie security, CSRF protection, and RBAC enforcement.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from fastapi.testclient import TestClient

from src.serving import api, auth

NEEDS_WEIGHTS = pytest.mark.skipif(
    not all(os.path.exists(f"models/generalist_v3_s{s}.zip") for s in (33, 44)),
    reason="trained weights are not in Git; run where models/generalist_v3_s*.zip exist",
)


@pytest.fixture
def client():
    """Fresh TestClient per test so session cookies never leak across tests."""
    return TestClient(api.app)


@pytest.fixture
def temp_registry(tmp_path, monkeypatch):
    """Isolate registry mutations to a temporary file."""
    reg = tmp_path / "reg.json"
    reg.write_text(
        json.dumps({"production": {"model_id": "generalist_v3_s44", "model_path": "models/generalist_v3_s44.zip"},
                    "history": [], "candidates": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("REGISTRY_FILE", str(reg))
    return str(reg)


@pytest.fixture
def auth_env(monkeypatch, temp_registry):
    """Enable strict GitHub OAuth + RBAC for a test without touching real .env secrets."""
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("GITHUB_CLIENT_ID", "test_client_id")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "test_client_secret")
    monkeypatch.delenv("GITHUB_REDIRECT_URI", raising=False)
    monkeypatch.setenv("AUTH_JWT_SECRET", "test-only-super-secret-jwt-signing-key-32b")
    monkeypatch.setenv("AUTH_APPROVERS", "Dilraj07,Kathan1010")
    monkeypatch.setenv("AUTH_OPERATORS", "op_user")
    monkeypatch.delenv("AUTH_ALLOWED_ORGS", raising=False)
    monkeypatch.setenv("AUTH_ALLOW_PUBLIC_VIEWER", "true")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "auto")
    monkeypatch.setenv("AUTH_COOKIE_SAMESITE", "lax")
    monkeypatch.delenv("API_KEY", raising=False)


def _mock_github_transport(user_payload: Dict[str, Any], orgs_payload: Any = None) -> httpx.MockTransport:
    """Create an httpx MockTransport simulating GitHub's token and user APIs."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == auth.GITHUB_TOKEN_URL:
            return httpx.Response(200, json={"access_token": "gho_test_token", "token_type": "bearer"})
        if url == auth.GITHUB_USER_URL:
            return httpx.Response(200, json=user_payload)
        if url == auth.GITHUB_USER_ORGS_URL:
            return httpx.Response(200, json=orgs_payload or [])
        return httpx.Response(404, json={"error": "unexpected URL"})

    return httpx.MockTransport(handler)


def _patch_httpx_mock(monkeypatch, transport: httpx.MockTransport) -> None:
    real_async_client = httpx.AsyncClient

    def _factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(auth.httpx, "AsyncClient", _factory)


def _mint_user_jwt(login: str, role: str, secret: str = "test-only-super-secret-jwt-signing-key-32b") -> str:
    return auth.encode_jwt(
        {
            "sub": f"id_{login}",
            "login": login,
            "name": login,
            "avatar_url": "",
            "role": role,
            "jti": f"jti_{login}_{time.time_ns()}",
        },
        secret=secret,
        ttl_seconds=3600,
    )


def test_jwt_roundtrip_and_tamper_rejection():
    secret = "unit-test-secret-key"
    token = auth.encode_jwt({"sub": "1", "login": "Dilraj07", "role": "approver", "jti": "abc"}, secret, 600)
    claims = auth.decode_jwt(token, secret)
    assert claims["login"] == "Dilraj07" and claims["role"] == "approver"

    # Tamper payload
    h, p, s = token.split(".")
    bad_p = auth._b64u_encode(json.dumps({"iss": "energy-rl-controller", "aud": "energy-rl-ui",
                                          "exp": int(time.time()) + 600, "role": "approver", "login": "evil"}).encode())
    with pytest.raises(ValueError):
        auth.decode_jwt(f"{h}.{bad_p}.{s}", secret)

    # alg=none attack
    none_h = auth._b64u_encode(b'{"alg":"none","typ":"JWT"}')
    with pytest.raises(ValueError):
        auth.decode_jwt(f"{none_h}.{p}.{s}", secret)

    # Expired token
    expired = auth.encode_jwt({"sub": "1", "login": "Dilraj07", "role": "approver"}, secret, -10)
    with pytest.raises(ValueError):
        auth.decode_jwt(expired, secret)


def test_github_oauth_flow_local_and_proxied_https(client, auth_env, monkeypatch):
    transport = _mock_github_transport({"id": 42, "login": "Dilraj07", "name": "Dilraj", "avatar_url": "https://x/a.png"})
    _patch_httpx_mock(monkeypatch, transport)

    # 1. Local login redirect + PKCE + state cookie
    login_resp = client.get("/auth/github/login?next=/sim", follow_redirects=False)
    assert login_resp.status_code == 302
    loc = urlparse(login_resp.headers["location"])
    qs = parse_qs(loc.query)
    assert loc.netloc == "github.com"
    assert qs["client_id"] == ["test_client_id"]
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["redirect_uri"] == ["http://testserver/auth/github/callback"]
    assert login_resp.cookies.get(auth.OAUTH_STATE_COOKIE_NAME)

    # 2. Proxy-aware redirect URI + Secure cookie flag on HTTPS deployment
    https_client = TestClient(api.app)
    https_login = https_client.get(
        "/auth/github/login",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "energy-rl.hf.space"},
        follow_redirects=False,
    )
    assert https_login.status_code == 302
    https_qs = parse_qs(urlparse(https_login.headers["location"]).query)
    assert https_qs["redirect_uri"] == ["https://energy-rl.hf.space/auth/github/callback"]
    assert "Secure" in https_login.headers.get("set-cookie", "")

    # 3. Callback exchanges code, validates state, sets HttpOnly session cookie on client
    cb_resp = client.get(
        f"/auth/github/callback?code=gh_code_123&state={qs['state'][0]}",
        follow_redirects=False,
    )
    assert cb_resp.status_code == 302
    assert cb_resp.headers["location"] == "/sim"
    assert "HttpOnly" in cb_resp.headers.get("set-cookie", "")
    assert client.cookies.get(auth.SESSION_COOKIE_NAME)

    # 4. /auth/me reports verified GitHub identity and approver role
    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["login"] == "Dilraj07"
    assert me.json()["handle"] == "@Dilraj07"
    assert me.json()["role"] == "approver"


def test_oauth_state_mismatch_is_rejected(client, auth_env):
    login_resp = client.get("/auth/github/login", follow_redirects=False)
    assert login_resp.status_code == 302
    bad = client.get("/auth/github/callback?code=abc&state=wrong_state", follow_redirects=False)
    assert bad.status_code == 400


def test_rbac_blocks_unauthenticated_and_low_privilege_users(client, auth_env, monkeypatch):
    # Unauthenticated calls fail with 401
    assert client.post("/registry/activate", json={"model_id": "generalist_v3_s33"}).status_code == 401
    assert client.post("/registry/rollback-previous", json={}).status_code == 401
    assert client.post("/demo/drift/run", json={"mode": "none"}).status_code == 401

    # Machine API_KEY alone cannot call human governance endpoints
    monkeypatch.setenv("API_KEY", "machine-secret-key")
    r_key = client.post(
        "/registry/activate",
        headers={"X-API-Key": "machine-secret-key"},
        json={"model_id": "generalist_v3_s33", "approved_by": "machine"},
    )
    assert r_key.status_code == 401

    # Viewer role is forbidden from Drift Lab (operator) and Activate (approver)
    viewer_jwt = _mint_user_jwt("random_viewer", "viewer")
    assert client.post(
        "/demo/drift/run",
        headers={"Authorization": f"Bearer {viewer_jwt}"},
        json={"mode": "none", "severity": 0.0, "seed": 1},
    ).status_code == 403
    assert client.post(
        "/registry/activate",
        headers={"Authorization": f"Bearer {viewer_jwt}"},
        json={"model_id": "generalist_v3_s33"},
    ).status_code == 403

    # Operator can run Drift Lab, but cannot approve/activate Production
    op_jwt = _mint_user_jwt("op_user", "operator")
    assert client.post(
        "/demo/drift/run",
        headers={"Authorization": f"Bearer {op_jwt}"},
        json={"mode": "none", "severity": 0.0, "seed": 1},
    ).status_code == 200
    assert client.post(
        "/registry/activate",
        headers={"Authorization": f"Bearer {op_jwt}"},
        json={"model_id": "generalist_v3_s33"},
    ).status_code == 403


@NEEDS_WEIGHTS
def test_approver_identity_overrides_spoofed_approved_by(client, auth_env):
    api.load_model()

    approver_jwt = _mint_user_jwt("Dilraj07", "approver")
    r = client.post(
        "/registry/activate",
        headers={"Authorization": f"Bearer {approver_jwt}"},
        json={"model_id": "generalist_v3_s33", "approved_by": "spoofed_name", "reason": "auth test"},
    )
    assert r.status_code == 200
    assert r.json()["approved_by"] == "@Dilraj07"
    events = client.get("/registry/events", headers={"Authorization": f"Bearer {approver_jwt}"}).json()["events"]
    assert events[0]["by"] == "@Dilraj07"


def test_logout_revokes_jwt_and_cross_origin_cookie_is_blocked(client, auth_env):
    approver_jwt = _mint_user_jwt("Dilraj07", "approver")

    # Cross-origin cookie POST must be rejected (CSRF protection)
    csrf_client = TestClient(api.app)
    csrf_client.cookies.set(auth.SESSION_COOKIE_NAME, approver_jwt)
    csrf_resp = csrf_client.post(
        "/auth/logout",
        headers={"Origin": "https://evil.attacker.example"},
    )
    assert csrf_resp.status_code == 403

    # Legitimate logout revokes jti
    ok_out = client.post("/auth/logout", headers={"Authorization": f"Bearer {approver_jwt}"})
    assert ok_out.status_code == 200
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {approver_jwt}"}).status_code == 401


def test_fail_closed_when_auth_required_without_oauth_config(client, temp_registry, monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.delenv("GITHUB_CLIENT_ID", raising=False)
    monkeypatch.delenv("GITHUB_CLIENT_SECRET", raising=False)
    resp = client.post("/registry/activate", json={"model_id": "generalist_v3_s33"})
    assert resp.status_code == 503


def test_downward_role_preview_allows_downgrade_and_blocks_escalation(client, auth_env):
    admin_jwt = _mint_user_jwt("Dilraj07", "platform_admin")
    # Downgrade platform_admin -> viewer
    down = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {admin_jwt}", "X-Act-As-Role": "viewer"},
    )
    assert down.status_code == 200
    body = down.json()
    assert body["actual_role"] == "platform_admin"
    assert body["role"] == "viewer"
    assert body["is_impersonating"] is True
    assert "approve_models" in body["extra_permissions"]
    # Lowered role is blocked from approver endpoint
    blocked = client.post(
        "/registry/activate",
        json={"model_id": "generalist_v3_s33"},
        headers={"Authorization": f"Bearer {admin_jwt}", "X-Act-As-Role": "viewer"},
    )
    assert blocked.status_code == 403

    # Escalation viewer -> platform_admin is ignored
    viewer_jwt = _mint_user_jwt("ViewerBob", "viewer")
    esc_resp = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {viewer_jwt}", "X-Act-As-Role": "platform_admin"},
    )
    assert esc_resp.status_code == 200
    assert esc_resp.json()["role"] == "viewer"
    assert esc_resp.json()["is_impersonating"] is False
