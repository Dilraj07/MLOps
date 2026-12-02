"""
Production-grade GitHub OAuth 2.0 (Authorization Code + PKCE) and stateless HS256 JWT
session authentication with role-based access control (RBAC) for the Energy RL Controller.

Designed to run identically in local development (``http://localhost:8000``) and behind
HTTPS reverse proxies / containers (Docker Compose, GHCR, Hugging Face Spaces) using
``X-Forwarded-Proto`` / ``Host`` headers and environment-driven role allowlists.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, FrozenSet, Optional
from urllib.parse import urlencode, urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse

from src.governance.rbac import (
    ROLE_PERMISSIONS,
    get_permissions_for_role,
    has_permission,
    resolve_user_role,
)
from src.serving.audit_store import audit_store
from src.serving.logger import logger

try:
    from dotenv import dotenv_values as _dotenv_values
    for _k, _v in _dotenv_values(".env").items():
        if _v is not None and (_k.startswith(("GITHUB_", "AUTH_")) or _k == "CORS_ORIGINS"):
            os.environ.setdefault(_k, _v)
except ImportError:
    pass

SESSION_COOKIE_NAME = "energyrl_session"
OAUTH_STATE_COOKIE_NAME = "energyrl_oauth_state"

GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_USER_URL = "https://api.github.com/user"
GITHUB_USER_ORGS_URL = "https://api.github.com/user/orgs"

ROLE_HIERARCHY: Dict[str, int] = {
    "viewer": 1,
    "data_scientist": 1,
    "ml_engineer": 2,
    "ml_platform_engineer": 2,
    "model_owner": 2,
    "model_reviewer": 2,
    "auditor": 2,
    "operator": 2,  # Legacy alias retained for existing automation/tests
    "governance_officer": 3,
    "security_admin": 3,
    "deployment_approver": 3,
    "approver": 3,
    "platform_admin": 4,
}


def role_permissions(role: Optional[str]) -> Dict[str, bool]:
    """Return fine-grained capability flags for an authenticated RBAC role."""
    return get_permissions_for_role(role)

# Process-local fallback secret used ONLY when AUTH_JWT_SECRET is unset outside strict prod.
_EPHEMERAL_SECRET = secrets.token_urlsafe(32)
_EPHEMERAL_WARNED = False

# Bounded in-memory revocation set for logged-out JWT IDs (jti -> exp timestamp)
_REVOKED_JTIS: Dict[str, float] = {}
_REVOKED_LOCK = threading.Lock()

# Sliding-window rate limiter for OAuth endpoints (ip -> deque of request timestamps)
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
_RATE_LOCK = threading.Lock()


@dataclass(frozen=True)
class AuthUser:
    """Verified human identity extracted from a signed session JWT."""

    sub: str
    login: str
    name: str
    avatar_url: str
    role: str
    jti: str = ""
    actual_role: str = ""

    @property
    def handle(self) -> str:
        """Canonical GitHub handle prefixed with ``@`` for audit records."""
        return f"@{self.login}"

    @property
    def true_role(self) -> str:
        """The user's real assigned role before any downward authority preview."""
        return self.actual_role or self.role


@dataclass(frozen=True)
class AuthSettings:
    """Runtime authentication configuration read from environment variables."""

    auth_required: bool
    github_client_id: str
    github_client_secret: str
    github_redirect_uri: str
    jwt_secret: str
    jwt_ttl_seconds: int
    approvers: FrozenSet[str]
    auditors: FrozenSet[str]
    operators: FrozenSet[str]
    viewers: FrozenSet[str]
    allowed_orgs: FrozenSet[str]
    allow_public_viewer: bool
    cookie_secure_mode: str
    cookie_samesite: str

    @property
    def github_configured(self) -> bool:
        """True when both GitHub OAuth client ID and secret are configured."""
        return bool(self.github_client_id and self.github_client_secret)


def _parse_bool(val: Optional[str], default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv_set(val: Optional[str]) -> FrozenSet[str]:
    if not val:
        return frozenset()
    items = [item.strip().lstrip("@").lower() for item in val.split(",") if item.strip()]
    return frozenset(items)


def get_auth_settings() -> AuthSettings:
    """Load current auth settings from environment variables.

    Reads ``os.environ`` dynamically so container restarts and test overrides take
    effect without stale module globals.
    """
    global _EPHEMERAL_WARNED
    auth_required = _parse_bool(os.getenv("AUTH_REQUIRED"), default=False)
    jwt_secret = (os.getenv("AUTH_JWT_SECRET") or "").strip()
    if not jwt_secret:
        if not _EPHEMERAL_WARNED:
            logger.warning(
                "AUTH_JWT_SECRET is not set; using an ephemeral per-process key. "
                "Set AUTH_JWT_SECRET in production so sessions survive restarts."
            )
            _EPHEMERAL_WARNED = True
        jwt_secret = _EPHEMERAL_SECRET

    samesite = (os.getenv("AUTH_COOKIE_SAMESITE") or "lax").strip().lower()
    if samesite not in {"lax", "strict", "none"}:
        samesite = "lax"

    secure_mode = (os.getenv("AUTH_COOKIE_SECURE") or "auto").strip().lower()
    if secure_mode not in {"auto", "true", "false"}:
        secure_mode = "auto"

    try:
        ttl = max(300, int(os.getenv("AUTH_JWT_TTL_SECONDS", "28800")))
    except ValueError:
        ttl = 28800

    return AuthSettings(
        auth_required=auth_required,
        github_client_id=(os.getenv("GITHUB_CLIENT_ID") or "").strip(),
        github_client_secret=(os.getenv("GITHUB_CLIENT_SECRET") or "").strip(),
        github_redirect_uri=(os.getenv("GITHUB_REDIRECT_URI") or "").strip(),
        jwt_secret=jwt_secret,
        jwt_ttl_seconds=ttl,
        approvers=_parse_csv_set(os.getenv("AUTH_APPROVERS")),
        auditors=_parse_csv_set(os.getenv("AUTH_AUDITORS")),
        operators=_parse_csv_set(os.getenv("AUTH_OPERATORS")),
        viewers=_parse_csv_set(os.getenv("AUTH_VIEWERS")),
        allowed_orgs=_parse_csv_set(os.getenv("AUTH_ALLOWED_ORGS")),
        allow_public_viewer=_parse_bool(os.getenv("AUTH_ALLOW_PUBLIC_VIEWER"), default=True),
        cookie_secure_mode=secure_mode,
        cookie_samesite=samesite,
    )


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def encode_jwt(payload: Dict[str, Any], secret: str, ttl_seconds: int) -> str:
    """Create a compact RFC 7519 HS256 JWT signed with ``secret``."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    claims = {
        "iss": "energy-rl-controller",
        "aud": "energy-rl-ui",
        "iat": now,
        "exp": now + ttl_seconds,
        **payload,
    }
    signing_input = (
        f"{_b64u_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64u_encode(json.dumps(claims, separators=(',', ':')).encode('utf-8'))}"
    )
    sig = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64u_encode(sig)}"


def decode_jwt(token: str, secret: str) -> Dict[str, Any]:
    """Verify an HS256 JWT signature, algorithm, issuer, audience, and expiry."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}"
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    try:
        provided_sig = _b64u_decode(sig_b64)
        header = json.loads(_b64u_decode(header_b64).decode("utf-8"))
        claims = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Invalid JWT encoding") from exc

    if not hmac.compare_digest(expected_sig, provided_sig):
        raise ValueError("Invalid JWT signature")
    if header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")
    if claims.get("iss") != "energy-rl-controller" or claims.get("aud") != "energy-rl-ui":
        raise ValueError("Invalid JWT claims")
    now = int(time.time())
    if int(claims.get("exp", 0)) <= now:
        raise ValueError("JWT expired")
    jti = claims.get("jti")
    if jti and _is_revoked(str(jti)):
        raise ValueError("JWT revoked")
    return claims


def _revoke_jti(jti: str, exp: float) -> None:
    if not jti:
        return
    now = time.time()
    with _REVOKED_LOCK:
        expired = [k for k, v in _REVOKED_JTIS.items() if v <= now]
        for k in expired:
            _REVOKED_JTIS.pop(k, None)
        _REVOKED_JTIS[jti] = exp


def _is_revoked(jti: str) -> bool:
    now = time.time()
    with _REVOKED_LOCK:
        exp = _REVOKED_JTIS.get(jti)
        if exp is None:
            return False
        if exp <= now:
            _REVOKED_JTIS.pop(jti, None)
            return False
        return True


def _check_rate_limit(client_ip: str, limit: int = 30, window_seconds: float = 60.0) -> None:
    now = time.time()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and now - bucket[0] > window_seconds:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(status_code=429, detail="Too many authentication attempts; try again shortly.")
        bucket.append(now)


def _is_https_request(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto:
        return proto == "https"
    return request.url.scheme == "https"


def _cookie_flags(request: Request, settings: AuthSettings) -> Dict[str, Any]:
    if settings.cookie_secure_mode == "true":
        secure = True
    elif settings.cookie_secure_mode == "false":
        secure = False
    else:
        secure = _is_https_request(request)
    samesite = settings.cookie_samesite
    # Modern browsers reject SameSite=None without Secure=True.
    if samesite == "none" and not secure:
        samesite = "lax"
    return {
        "httponly": True,
        "secure": secure,
        "samesite": samesite,
        "path": "/",
    }


def resolve_redirect_uri(request: Request, settings: AuthSettings) -> str:
    """Return configured callback URI or derive it from proxy-aware request headers."""
    if settings.github_redirect_uri:
        return settings.github_redirect_uri
    scheme = request.headers.get("x-forwarded-proto", "").split(",")[0].strip() or request.url.scheme
    host = request.headers.get("x-forwarded-host", "").split(",")[0].strip() or request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}/auth/github/callback"


def _sanitize_next_path(next_path: Optional[str]) -> str:
    if not next_path:
        return "/sim"
    candidate = next_path.strip()
    if candidate.startswith("/") and not candidate.startswith("//") and "\\" not in candidate:
        return candidate
    return "/sim"


def _resolve_role(login: str, orgs: FrozenSet[str], settings: AuthSettings) -> Optional[str]:
    norm = login.strip().lstrip("@").lower()
    if norm in settings.approvers:
        return "approver"
    if norm in settings.auditors:
        return "auditor"
    if norm in settings.operators:
        return "operator"
    if norm in settings.viewers:
        return "viewer"
    if settings.allowed_orgs:
        if orgs & settings.allowed_orgs:
            return "auditor"
        return None
    if settings.allow_public_viewer:
        return "viewer"
    return None


def _extract_bearer_or_cookie(request: Request) -> tuple[Optional[str], bool]:
    """Return ``(token, from_cookie)`` from ``Authorization: Bearer`` or session cookie."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token, False
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token, True
    return None, False


def _enforce_same_origin_for_cookie_mutation(request: Request) -> None:
    """Verify Origin/Referer on unsafe cookie-authenticated requests to block CSRF."""
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    source = origin or referer
    if not source:
        return
    parsed = urlparse(source)
    if not parsed.netloc:
        raise HTTPException(status_code=403, detail="Invalid request origin")
    expected_host = (
        request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        or request.headers.get("host")
        or request.url.netloc
    )
    allowed_extra = {
        urlparse(o.strip()).netloc
        for o in os.getenv("CORS_ORIGINS", "").split(",")
        if o.strip()
    }
    if parsed.netloc != expected_host and parsed.netloc not in allowed_extra:
        raise HTTPException(status_code=403, detail="Cross-origin cookie request rejected")


def _apply_act_as_role(request: Request, actual_role: str) -> str:
    """Allow an authenticated user to preview a role at or below their own level (never escalate)."""
    requested = (request.headers.get("X-Act-As-Role") or "").strip().lower()
    if not requested or requested not in ROLE_HIERARCHY:
        return actual_role
    if ROLE_HIERARCHY[requested] <= ROLE_HIERARCHY.get(actual_role, 0):
        return requested
    return actual_role


def try_get_authenticated_user(request: Request) -> Optional[AuthUser]:
    """Return verified ``AuthUser`` if a valid JWT cookie or Bearer token is present."""
    token, from_cookie = _extract_bearer_or_cookie(request)
    if not token:
        return None
    settings = get_auth_settings()
    try:
        claims = decode_jwt(token, settings.jwt_secret)
    except ValueError:
        return None
    if from_cookie:
        _enforce_same_origin_for_cookie_mutation(request)
    login = str(claims.get("login", ""))
    actual_role = resolve_user_role(f"@{login}" if login else "", str(claims.get("role", "viewer")))
    effective_role = _apply_act_as_role(request, actual_role)
    return AuthUser(
        sub=str(claims.get("sub", "")),
        login=login,
        name=str(claims.get("name", "")),
        avatar_url=str(claims.get("avatar_url", "")),
        role=effective_role,
        jti=str(claims.get("jti", "")),
        actual_role=actual_role,
    )


def get_current_user(request: Request) -> AuthUser:
    """FastAPI dependency requiring a valid authenticated session JWT."""
    token, from_cookie = _extract_bearer_or_cookie(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required. Sign in with GitHub.")
    settings = get_auth_settings()
    try:
        claims = decode_jwt(token, settings.jwt_secret)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired session: {exc}") from exc
    if from_cookie:
        _enforce_same_origin_for_cookie_mutation(request)
    login = str(claims.get("login", ""))
    actual_role = resolve_user_role(f"@{login}" if login else "", str(claims.get("role", "viewer")))
    effective_role = _apply_act_as_role(request, actual_role)
    return AuthUser(
        sub=str(claims.get("sub", "")),
        login=login,
        name=str(claims.get("name", "")),
        avatar_url=str(claims.get("avatar_url", "")),
        role=effective_role,
        jti=str(claims.get("jti", "")),
        actual_role=actual_role,
    )


def require_role(min_role: str, enforce_always: bool = False) -> Callable[[Request], Optional[AuthUser]]:
    """FastAPI dependency enforcing ``min_role`` when ``AUTH_REQUIRED=true`` (or ``enforce_always``).

    When ``AUTH_REQUIRED`` is false and ``enforce_always`` is false, returns the signed-in
    ``AuthUser`` if present or ``None`` so unconfigured local unit tests continue to run,
    while still rejecting invalid/forged tokens if supplied.
    """
    required_level = ROLE_HIERARCHY[min_role]

    def _dependency(request: Request) -> Optional[AuthUser]:
        settings = get_auth_settings()
        enforce = enforce_always or settings.auth_required
        token, _ = _extract_bearer_or_cookie(request)

        if enforce:
            if not settings.github_configured:
                raise HTTPException(
                    status_code=503,
                    detail="Authentication is required, but GitHub OAuth credentials are not configured.",
                )
            user = get_current_user(request)
            user_level = ROLE_HIERARCHY.get(user.role, 0)
            if user_level == 0:
                audit_store.record_audit_event(
                    category="auth",
                    action="access_denied_unassigned_role",
                    actor=user.handle,
                    role=user.role,
                    outcome="forbidden",
                    target=request.url.path,
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Forbidden: account @{user.login} has no assigned application role.",
                )
            if user_level < required_level:
                audit_store.record_audit_event(
                    category="auth",
                    action="access_denied_insufficient_role",
                    actor=user.handle,
                    role=user.role,
                    outcome="forbidden",
                    target=request.url.path,
                    details={"required_role": min_role},
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Forbidden: role '{min_role}' required (signed in as @{user.login}, role '{user.role}').",
                )
            return user

        # Optional mode: if caller sent a token, verify it; if sandbox sent X-Act-As-Role, enforce that level.
        if token:
            user = get_current_user(request)
            if ROLE_HIERARCHY.get(user.role, 0) == 0:
                raise HTTPException(
                    status_code=403,
                    detail=f"Forbidden: account @{user.login} has no assigned application role.",
                )
            return user
        act_as = (request.headers.get("X-Act-As-Role") or "").strip().lower()
        if act_as and act_as in ROLE_HIERARCHY and ROLE_HIERARCHY[act_as] < required_level:
            raise HTTPException(
                status_code=403,
                detail=f"Forbidden (previewing '{act_as}'): role '{min_role}' required.",
            )
        return None

    return _dependency


def require_role_or_api_key(min_role: str) -> Callable[[Request], Optional[AuthUser]]:
    """Allow machine clients presenting a valid ``X-API-Key`` on telemetry/inference routes
    while enforcing ``min_role`` for interactive user sessions when ``AUTH_REQUIRED=true``.
    """
    role_dep = require_role(min_role)

    def _dependency(request: Request) -> Optional[AuthUser]:
        configured_key = os.getenv("API_KEY")
        if configured_key and request.headers.get("X-API-Key") == configured_key:
            return None
        return role_dep(request)

    return _dependency


def require_permission(
    permission: str,
    resource_type: Optional[str] = None,
    resource_id_param: Optional[str] = None,
) -> Callable[[Request], Optional[AuthUser]]:
    """FastAPI dependency enforcing a fine-grained governance permission (with resource-level overrides)."""

    def _dependency(request: Request) -> Optional[AuthUser]:
        settings = get_auth_settings()
        token, _ = _extract_bearer_or_cookie(request)
        if not settings.auth_required and not token:
            act_as = (request.headers.get("X-Act-As-Role") or "").strip().lower()
            if act_as and act_as in ROLE_HIERARCHY and not has_permission(act_as, permission):
                raise HTTPException(
                    status_code=403,
                    detail=f"Forbidden (previewing '{act_as}'): permission '{permission}' required.",
                )
            return None

        if settings.auth_required and not settings.github_configured and not token:
            raise HTTPException(
                status_code=503,
                detail="Authentication is required, but GitHub OAuth credentials are not configured.",
            )

        user = get_current_user(request)
        res_id = request.path_params.get(resource_id_param) if resource_id_param else None
        if not has_permission(
            user.role,
            permission,
            user_handle=user.handle,
            resource_type=resource_type,
            resource_id=res_id,
        ):
            audit_store.record_audit_event(
                category="auth",
                action="permission_denied",
                actor=user.handle,
                role=user.role,
                outcome="forbidden",
                target=request.url.path,
                details={"required_permission": permission, "resource_id": res_id},
            )
            raise HTTPException(
                status_code=403,
                detail=f"Forbidden: permission '{permission}' required (signed in as @{user.login}, role '{user.role}').",
            )
        return user

    return _dependency


def _sim_error_redirect(message: str) -> RedirectResponse:
    return RedirectResponse(url=f"/sim?{urlencode({'auth_error': message})}", status_code=302)


def build_auth_router() -> APIRouter:
    """Create the ``/auth`` router for GitHub OAuth login, callback, session info, and logout."""
    router = APIRouter(prefix="/auth", tags=["authentication"])

    @router.get("/config")
    async def auth_config() -> Dict[str, Any]:
        """Public auth capability metadata consumed by the dashboard UI."""
        settings = get_auth_settings()
        return {
            "provider": "github",
            "github_configured": settings.github_configured,
            "auth_required": settings.auth_required,
            "approvers_configured": bool(settings.approvers),
            "auditors_configured": bool(settings.auditors or settings.operators),
            "roles": ["viewer", "auditor", "approver"],
            "role_hierarchy": dict(ROLE_HIERARCHY),
            "role_permissions": {r: role_permissions(r) for r in ROLE_HIERARCHY},
        }

    @router.get("/me")
    async def auth_me(user: AuthUser = Depends(get_current_user)) -> Dict[str, Any]:
        """Return the currently authenticated user's verified GitHub identity, role, and permissions."""
        if ROLE_HIERARCHY.get(user.role, 0) == 0:
            raise HTTPException(status_code=403, detail="Account has no assigned application role.")
        actual = user.true_role
        actual_perms = role_permissions(actual)
        eff_perms = role_permissions(user.role)
        actual_level = ROLE_HIERARCHY.get(actual, 0)
        broad_roles = ["platform_admin", "approver", "auditor", "viewer"]
        switchable = [
            r for r in broad_roles
            if ROLE_HIERARCHY.get(r, 0) <= actual_level
        ]
        if actual not in switchable and actual in ROLE_HIERARCHY:
            switchable.insert(0, actual)
        extra_perms = sorted([p for p, ok in actual_perms.items() if ok and not eff_perms.get(p)])
        return {
            "authenticated": True,
            "sub": user.sub,
            "login": user.login,
            "handle": user.handle,
            "name": user.name,
            "avatar_url": user.avatar_url,
            "role": user.role,
            "actual_role": actual,
            "is_impersonating": user.role != actual,
            "permissions": eff_perms,
            "actual_permissions": actual_perms,
            "extra_permissions": extra_perms,
            "switchable_roles": switchable,
        }

    @router.get("/github/login")
    async def github_login(request: Request, next: str = "/sim") -> Response:
        """Start GitHub OAuth 2.0 Authorization Code flow with PKCE and CSRF state."""
        client_ip = request.client.host if request.client else "unknown"
        _check_rate_limit(client_ip)
        settings = get_auth_settings()
        if not settings.github_configured:
            raise HTTPException(
                status_code=503,
                detail="GitHub OAuth is not configured (set GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET).",
            )

        state = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = _b64u_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
        safe_next = _sanitize_next_path(next)
        redirect_uri = resolve_redirect_uri(request, settings)

        state_jwt = encode_jwt(
            {
                "purpose": "oauth_state",
                "state": state,
                "code_verifier": code_verifier,
                "next": safe_next,
            },
            settings.jwt_secret,
            ttl_seconds=600,
        )

        params = {
            "client_id": settings.github_client_id,
            "redirect_uri": redirect_uri,
            "scope": "read:user read:org" if settings.allowed_orgs else "read:user",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        resp = RedirectResponse(url=f"{GITHUB_AUTHORIZE_URL}?{urlencode(params)}", status_code=302)
        flags = _cookie_flags(request, settings)
        resp.set_cookie(OAUTH_STATE_COOKIE_NAME, state_jwt, max_age=600, **flags)
        return resp

    @router.get("/github/callback", name="github_callback")
    async def github_callback(
        request: Request,
        code: Optional[str] = None,
        state: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Response:
        """Validate OAuth state, exchange code with GitHub, map RBAC role, and issue session cookie."""
        client_ip = request.client.host if request.client else "unknown"
        _check_rate_limit(client_ip)
        settings = get_auth_settings()
        if not settings.github_configured:
            raise HTTPException(status_code=503, detail="GitHub OAuth is not configured.")

        if error:
            return _sim_error_redirect(f"GitHub sign-in cancelled or failed: {error}")

        state_cookie = request.cookies.get(OAUTH_STATE_COOKIE_NAME)
        if not code or not state or not state_cookie:
            raise HTTPException(status_code=400, detail="Missing OAuth code, state, or state cookie.")

        try:
            state_claims = decode_jwt(state_cookie, settings.jwt_secret)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid or expired OAuth state: {exc}") from exc

        if state_claims.get("purpose") != "oauth_state" or not hmac.compare_digest(
            str(state_claims.get("state", "")), state
        ):
            raise HTTPException(status_code=400, detail="OAuth state mismatch (possible CSRF).")

        code_verifier = str(state_claims.get("code_verifier", ""))
        next_path = _sanitize_next_path(str(state_claims.get("next", "/sim")))
        redirect_uri = resolve_redirect_uri(request, settings)

        async with httpx.AsyncClient(timeout=10.0) as client:
            token_resp = await client.post(
                GITHUB_TOKEN_URL,
                headers={"Accept": "application/json", "User-Agent": "EnergyRL-MLOps"},
                data={
                    "client_id": settings.github_client_id,
                    "client_secret": settings.github_client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "code_verifier": code_verifier,
                },
            )
            if token_resp.status_code != 200:
                logger.warning("GitHub token exchange failed", extra={"extra_data": {"status": token_resp.status_code}})
                return _sim_error_redirect("GitHub token exchange failed.")
            token_data = token_resp.json()
            gh_access_token = token_data.get("access_token")
            if not gh_access_token:
                msg = token_data.get("error_description") or token_data.get("error") or "No access token from GitHub"
                return _sim_error_redirect(msg)

            gh_headers = {
                "Authorization": f"Bearer {gh_access_token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "EnergyRL-MLOps",
            }
            user_resp = await client.get(GITHUB_USER_URL, headers=gh_headers)
            if user_resp.status_code != 200:
                return _sim_error_redirect("Could not fetch GitHub user profile.")
            gh_user = user_resp.json()

            orgs: FrozenSet[str] = frozenset()
            if settings.allowed_orgs:
                orgs_resp = await client.get(GITHUB_USER_ORGS_URL, headers=gh_headers)
                if orgs_resp.status_code == 200:
                    orgs = frozenset(
                        str(o.get("login", "")).lower()
                        for o in orgs_resp.json()
                        if o.get("login")
                    )

        login = str(gh_user.get("login") or "").strip()
        if not login:
            return _sim_error_redirect("GitHub profile missing username.")

        role = _resolve_role(login, orgs, settings)
        if role is None:
            logger.warning("GitHub login rejected by org/role policy", extra={"extra_data": {"login": login}})
            audit_store.record_audit_event(
                category="auth",
                action="login_denied",
                actor=f"@{login}",
                role="none",
                outcome="forbidden",
                target="/auth/github/callback",
                details={"reason": "no_assigned_role_or_org"},
            )
            return _sim_error_redirect(f"GitHub user @{login} is not authorized for this deployment.")

        jti = secrets.token_urlsafe(12)
        session_jwt = encode_jwt(
            {
                "sub": str(gh_user.get("id", login)),
                "login": login,
                "name": str(gh_user.get("name") or login),
                "avatar_url": str(gh_user.get("avatar_url") or ""),
                "role": role,
                "jti": jti,
            },
            settings.jwt_secret,
            ttl_seconds=settings.jwt_ttl_seconds,
        )

        logger.info(
            f"GitHub OAuth login succeeded for @{login} (role={role})",
            extra={"extra_data": {"login": login, "role": role}},
        )
        audit_store.record_audit_event(
            category="auth",
            action="login_success",
            actor=f"@{login}",
            role=role,
            outcome="success",
            target=next_path,
        )

        resp = RedirectResponse(url=next_path, status_code=302)
        flags = _cookie_flags(request, settings)
        resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
        resp.set_cookie(SESSION_COOKIE_NAME, session_jwt, max_age=settings.jwt_ttl_seconds, **flags)
        return resp

    @router.post("/logout")
    async def logout(request: Request) -> JSONResponse:
        """Revoke the active JWT ID (if present) and clear the session cookie."""
        token, from_cookie = _extract_bearer_or_cookie(request)
        settings = get_auth_settings()
        if from_cookie and token:
            _enforce_same_origin_for_cookie_mutation(request)
        if token:
            try:
                claims = decode_jwt(token, settings.jwt_secret)
                _revoke_jti(str(claims.get("jti", "")), float(claims.get("exp", 0)))
                audit_store.record_audit_event(
                    category="auth",
                    action="logout",
                    actor=f"@{claims.get('login', 'unknown')}",
                    role=str(claims.get("role", "none")),
                    outcome="success",
                    target="/auth/logout",
                )
            except ValueError:
                pass
        resp = JSONResponse({"status": "signed_out"})
        resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
        return resp

    return router

