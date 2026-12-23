"""Drop what only the retired agent runtimes used (ADR 0015).

``model_connections`` held each user's own provider credentials (an encrypted
API key or a ChatGPT sign-in reference); ``capability_tokens`` recorded the
tokens that let the external runtime call back into the control plane. The agent
now runs in-process on one key the operator sets, and neither is read or written.
The columns go with them: ``session_settings.ai_profile_id`` and
``run_configuration_snapshots.ai_profile_id`` named a connection, and
``runtime_bindings.connection_id`` recorded which one a run used.

This destroys whatever a deployment kept there, including the references to
users' stored credentials. Take a database backup before applying it if there is
any chance the rows are wanted. The encrypted credential files themselves live
in the state volume, outside the database; this revision does not touch them.

Every statement is guarded, as the rest of the chain is (see
``toxagent/persistence/migration_helpers.py``): ``0001`` builds its baseline from
the *current* metadata, so a database created after these left the metadata
arrives here with nothing to drop.

``downgrade`` recreates the tables and columns empty so that the older
revisions' own downgrades, which drop them unconditionally, still run. It does
not restore rows.

Revision ID: 0033_drop_legacy_runtime_storage
Revises: 0032_ai_usage_daily
"""
from alembic import op
import sqlalchemy as sa

from toxagent.persistence.migration_helpers import column_exists, index_exists, table_exists

revision = "0033_drop_legacy_runtime_storage"
down_revision = "0032_ai_usage_daily"
branch_labels = None
depends_on = None

ID = sa.String(40)
JSON = sa.JSON()
TS = sa.DateTime(timezone=True)

_COLUMNS = (
    ("session_settings", "ai_profile_id"),
    ("run_configuration_snapshots", "ai_profile_id"),
    ("runtime_bindings", "connection_id"),
)


def upgrade() -> None:
    if table_exists("capability_tokens"):
        op.drop_table("capability_tokens")
    if table_exists("model_connections"):
        op.drop_table("model_connections")
    for table, column in _COLUMNS:
        if column_exists(table, column):
            with op.batch_alter_table(table) as batch:
                batch.drop_column(column)


def downgrade() -> None:
    for table, column in _COLUMNS:
        if table_exists(table) and not column_exists(table, column):
            with op.batch_alter_table(table) as batch:
                batch.add_column(sa.Column(column, ID, nullable=True))
    if not table_exists("model_connections"):
        op.create_table(
            "model_connections",
            sa.Column("id", ID, primary_key=True),
            sa.Column("owner_id", sa.String(255), nullable=False),
            sa.Column("provider_id", sa.String(128), nullable=False),
            sa.Column("model_id", sa.String(128), nullable=False),
            sa.Column("display_name", sa.String(160), nullable=False, server_default=""),
            sa.Column("base_url", sa.Text()),
            sa.Column("auth_mode", sa.String(32), nullable=False),
            sa.Column("credential_ref", sa.String(255)),
            sa.Column("capabilities", JSON, nullable=False),
            sa.Column("status", sa.String(24), nullable=False),
            sa.Column("created_at", TS, nullable=False),
            sa.Column("updated_at", TS, nullable=False),
        )
    if not index_exists("model_connections", "ix_model_connections_owner"):
        op.create_index("ix_model_connections_owner", "model_connections", ["owner_id", "created_at"])
    if not table_exists("capability_tokens"):
        op.create_table(
            "capability_tokens",
            sa.Column("jti", sa.String(64), primary_key=True),
            sa.Column("session_id", ID, sa.ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False),
            sa.Column("run_id", ID, sa.ForeignKey("runs.id"), nullable=False),
            sa.Column("runtime_binding_id", ID, sa.ForeignKey("runtime_bindings.id")),
            sa.Column("allowed_tools", JSON, nullable=False),
            sa.Column("issued_at", TS, nullable=False),
            sa.Column("expires_at", TS, nullable=False),
            sa.Column("revoked_at", TS),
        )
