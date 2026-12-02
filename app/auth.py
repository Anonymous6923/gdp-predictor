"""Phase 2: Lightweight API-key authentication and role-based access.

Roles:
  * admin   — full access incl. admin endpoints
  * analyst — create/edit workspaces and scenarios
  * viewer  — read-only

Auth is via an ``X-API-Key`` header matched against ``users.api_key``. When
``API_KEYS_ENABLED`` is false (default in dev) auth is open and a synthetic
"local" analyst identity is returned so the app stays frictionless locally.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import AuditLog, User

settings = get_settings()

ROLES = ("admin", "analyst", "viewer")


@dataclass
class Identity:
    id: int | None
    email: str
    display_name: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def can_write(self) -> bool:
        return self.role in ("admin", "analyst")


def generate_api_key() -> str:
    return secrets.token_urlsafe(32)[:64]


def create_user(db: Session, email: str, display_name: str, role: str = "viewer") -> User:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    user = User(
        email=email, display_name=display_name, role=role,
        api_key=generate_api_key(),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    _audit(db, user.id, "user.create", f"{email} ({role})")
    return user


def _audit(db: Session, user_id: int | None, action: str, detail: str | None = None) -> None:
    db.add(AuditLog(user_id=user_id, action=action, detail=detail))
    db.commit()


def resolve_identity(db: Session, x_api_key: str | None) -> Identity:
    """Return the caller identity from the API key, or a local dev identity.

    In dev (API keys disabled) a persistent local admin user is created on first
    use so downstream features (workspaces, audit) have a real owner row.
    """
    if not settings.api_keys_enabled:
        local = db.scalar(select(User).where(User.email == "local@dev"))
        if not local:
            local = User(
                email="local@dev", display_name="Local Analyst",
                role="admin", api_key=generate_api_key(),
            )
            db.add(local)
            db.commit()
            db.refresh(local)
        return Identity(id=local.id, email=local.email,
                        display_name=local.display_name, role=local.role)
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key")
    user = db.scalar(select(User).where(User.api_key == x_api_key))
    if not user:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return Identity(id=user.id, email=user.email,
                    display_name=user.display_name, role=user.role)


def require_role(identity: Identity, *allowed: str) -> None:
    if identity.role not in allowed:
        raise HTTPException(
            status_code=403,
            detail=f"role '{identity.role}' not permitted; need one of {allowed}",
        )


def audit(db: Session, identity: Identity, action: str, detail: str | None = None) -> None:
    _audit(db, identity.id, action, detail)


# --- FastAPI dependencies ---------------------------------------------------
def get_identity(
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> Identity:
    """Resolve the caller identity using the request-scoped DB session."""
    return resolve_identity(db, x_api_key)