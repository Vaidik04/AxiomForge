"""Argon2id password hashing, signed session tokens, RBAC, and audit logging."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from axiomforge_api.core.config import get_settings
from axiomforge_api.db.models import AuditEvent, User, WorkspaceMembership, WorkspaceRole
from axiomforge_api.db.session import get_db

_ph = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _ph.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify password against Argon2id hash."""
    try:
        return bool(_ph.verify(password_hash, password))
    except VerifyMismatchError:
        return False


def create_signed_token(payload: dict[str, object], *, ttl_seconds: int = 3600) -> str:
    """Create an HMAC-SHA256 signed token with expiration."""
    secret = get_settings().axiomforge_secret_key.encode("utf-8")
    body = {**payload, "exp": int(time.time()) + ttl_seconds, "nonce": secrets.token_hex(8)}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_signed_token(token: str) -> dict[str, object]:
    """Verify signature and expiration of a signed token."""
    try:
        b64, sig = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed session token."
        ) from exc

    secret = get_settings().axiomforge_secret_key.encode("utf-8")
    expected = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session token signature."
        )

    payload = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session has expired.")
    return dict(payload)


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    """Resolve authenticated user from Authorization Bearer header or secure session cookie."""
    auth_header = request.headers.get("Authorization", "")
    token = ""
    if auth_header.startswith("Bearer "):
        token = auth_header.removeprefix("Bearer ").strip()
    elif "axiomforge_session" in request.cookies:
        token = request.cookies["axiomforge_session"]

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required."
        )

    payload = verify_signed_token(token)
    user_id = str(payload.get("sub", ""))
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="User account not found."
        )
    return user


def require_workspace_role(
    db: Session,
    *,
    workspace_id: str,
    user_id: str,
    allowed_roles: set[WorkspaceRole],
) -> WorkspaceMembership:
    """Enforce server-side workspace ownership and RBAC role check."""
    membership = (
        db.query(WorkspaceMembership)
        .filter(
            WorkspaceMembership.workspace_id == workspace_id,
            WorkspaceMembership.user_id == user_id,
        )
        .first()
    )
    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: user is not a member of this workspace.",
        )
    if WorkspaceRole(membership.role) not in allowed_roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{membership.role}' lacks permission for this action.",
        )
    return membership


def record_audit_event(
    db: Session,
    *,
    workspace_id: str,
    actor_user_id: str | None,
    action: str,
    resource_type: str,
    resource_id: str,
    details: dict[str, object] | None = None,
) -> None:
    """Persist an immutable audit log entry."""
    ev = AuditEvent(
        workspace_id=workspace_id,
        actor_user_id=actor_user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details_json=details or {},
    )
    db.add(ev)
