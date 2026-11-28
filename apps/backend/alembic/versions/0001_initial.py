"""Initial AXIOMFORGE PostgreSQL schema.

Revision ID: 0001_initial
Create Date: 2026-11-28
"""

from __future__ import annotations

from alembic import op

from axiomforge_api.db.models import Base

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
