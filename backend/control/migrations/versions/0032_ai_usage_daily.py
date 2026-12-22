"""The daily ledger of what the workspace's model key has spent (ADR 0015).

Additive: one new table. The tables the previous runtime used
(``model_connections``, ``capability_tokens``) are left as they are; nothing
writes them any more.

Guarded like the rest of the chain: ``0001`` builds its baseline from the current
metadata, so a new database already has the table when it arrives here.

Revision ID: 0032_ai_usage_daily
Revises: 0031_drop_unused_kernel_tables
"""
from alembic import op
import sqlalchemy as sa

from toxagent.persistence.migration_helpers import table_exists

revision = "0032_ai_usage_daily"
down_revision = "0031_drop_unused_kernel_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if not table_exists("ai_usage_daily"):
        op.create_table(
            "ai_usage_daily",
            sa.Column("owner_id", sa.String(255), nullable=False),
            sa.Column("day", sa.String(10), nullable=False),
            sa.Column("runs", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("tokens", sa.BigInteger(), nullable=False, server_default="0"),
            sa.PrimaryKeyConstraint("owner_id", "day", name="pk_ai_usage_daily"),
        )


def downgrade() -> None:
    if table_exists("ai_usage_daily"):
        op.drop_table("ai_usage_daily")
