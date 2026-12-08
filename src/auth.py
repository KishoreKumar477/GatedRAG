import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.config import settings

TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    sub: str
    tenant_id: str
    user_role: int


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode((segment + padding).encode("ascii"))


def mint_jwt(*, sub: str, tenant_id: str, user_role: int, ttl_minutes: int | None = None) -> str:
    if not TENANT_RE.match(tenant_id):
        raise ValueError("Invalid tenant_id format.")
    if not isinstance(user_role, int) or isinstance(user_role, bool) or not (1 <= user_role <= 4):
        raise ValueError("user_role must be an integer between 1 and 4.")

    now = int(time.time())
    ttl = ttl_minutes if ttl_minutes is not None else settings.jwt_ttl_minutes
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": sub,
        "tenant_id": tenant_id,
        "user_role": user_role,
        "iat": now,
        "exp": now + int(ttl * 60),
    }

    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")

    sig = hmac.new(
        settings.jwt_secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def verify_jwt(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT token.")

    h_b64, p_b64, s_b64 = parts
    try:
        header = json.loads(_b64url_decode(h_b64))
        payload = json.loads(_b64url_decode(p_b64))
        provided_sig = _b64url_decode(s_b64)
    except Exception as exc:
        raise ValueError("Invalid base64url or JSON payload in JWT.") from exc

    if header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm.")

    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(
        settings.jwt_secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()

    if not hmac.compare_digest(provided_sig, expected_sig):
        raise ValueError("Invalid JWT signature.")

    now = int(time.time())
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or exp <= now:
        raise ValueError("JWT token has expired.")

    sub = payload.get("sub")
    tenant_id = payload.get("tenant_id")
    user_role = payload.get("user_role")

    if not isinstance(sub, str) or not sub:
        raise ValueError("Missing 'sub' claim.")
    if not isinstance(tenant_id, str) or not TENANT_RE.match(tenant_id):
        raise ValueError("Invalid or missing 'tenant_id' claim.")
    if not isinstance(user_role, int) or isinstance(user_role, bool) or not (1 <= user_role <= 4):
        raise ValueError("Invalid or missing 'user_role' claim.")

    return payload


async def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        claims = verify_jwt(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return Principal(
        sub=claims["sub"],
        tenant_id=claims["tenant_id"],
        user_role=claims["user_role"],
    )


def require_min_role(min_role: int):
    async def _dep(principal: Principal = Depends(get_current_principal)) -> Principal:
        if principal.user_role < min_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role level >= {min_role} required (current role={principal.user_role}).",
            )
        return principal

    return _dep
