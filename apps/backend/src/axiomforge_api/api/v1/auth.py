"""Authentication, email verification, secure sessions, and password reset endpoints."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from axiomforge_api.core.security import (
    create_signed_token,
    get_current_user,
    hash_password,
    record_audit_event,
    verify_password,
)
from axiomforge_api.db.models import User, Workspace, WorkspaceMembership, WorkspaceRole
from axiomforge_api.db.session import get_db

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class PasswordResetConfirm(BaseModel):
    token: str
    new_password: str = Field(min_length=8, max_length=128)


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: Session = Depends(get_db)) -> dict[str, str]:
    existing = db.query(User).filter(User.email == body.email.lower()).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Email is already registered.")

    verif_token = secrets.token_urlsafe(24)
    user = User(
        email=body.email.lower(),
        full_name=body.full_name,
        password_hash=hash_password(body.password),
        email_verified=False,
        verification_token=verif_token,
    )
    db.add(user)
    db.flush()

    ws = Workspace(name=f"{body.full_name}'s Workspace", slug=f"ws-{user.id[:8]}")
    db.add(ws)
    db.flush()

    db.add(
        WorkspaceMembership(
            workspace_id=ws.id,
            user_id=user.id,
            role=WorkspaceRole.OWNER.value,
        )
    )
    record_audit_event(
        db,
        workspace_id=ws.id,
        actor_user_id=user.id,
        action="user.registered",
        resource_type="user",
        resource_id=user.id,
    )
    db.commit()
    return {
        "user_id": user.id,
        "workspace_id": ws.id,
        "verification_token": verif_token,
    }


@router.post("/verify-email")
def verify_email(token: str, db: Session = Depends(get_db)) -> dict[str, bool]:
    user = db.query(User).filter(User.verification_token == token).first()
    if user is None:
        raise HTTPException(status_code=400, detail="Invalid verification token.")
    user.email_verified = True
    user.verification_token = None
    db.commit()
    return {"email_verified": True}


@router.post("/login")
def login(body: LoginRequest, response: Response, db: Session = Depends(get_db)) -> dict[str, str]:
    user = db.query(User).filter(User.email == body.email.lower()).first()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_signed_token({"sub": user.id, "email": user.email}, ttl_seconds=3600)
    response.set_cookie(
        key="axiomforge_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=3600,
    )
    return {"access_token": token, "token_type": "bearer", "user_id": user.id}


@router.post("/password-reset/request")
def request_password_reset(email: str, db: Session = Depends(get_db)) -> dict[str, str]:
    user = db.query(User).filter(User.email == email.lower()).first()
    if user is not None:
        user.reset_token = secrets.token_urlsafe(24)
        db.commit()
        return {"reset_token": user.reset_token}
    return {"status": "if_account_exists_reset_issued"}


@router.post("/password-reset/confirm")
def confirm_password_reset(
    body: PasswordResetConfirm, db: Session = Depends(get_db)
) -> dict[str, bool]:
    user = db.query(User).filter(User.reset_token == body.token).first()
    if user is None:
        raise HTTPException(status_code=400, detail="Invalid password reset token.")
    user.password_hash = hash_password(body.new_password)
    user.reset_token = None
    db.commit()
    return {"password_reset": True}


@router.get("/me")
def me(current_user: User = Depends(get_current_user)) -> dict[str, object]:
    return {
        "id": current_user.id,
        "email": current_user.email,
        "full_name": current_user.full_name,
        "email_verified": current_user.email_verified,
    }
