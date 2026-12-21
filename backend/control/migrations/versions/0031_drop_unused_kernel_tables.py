"""Drop the six tables no code reads or writes any more.

``cases``, ``case_revisions``, ``investigation_plans``, ``investigation_steps`` and
``kernel_transitions`` belonged to the agent kernel ADR 0011 superseded (0004);
``concurrency_slots`` held the cross-worker concurrency caps of the external-worker
scheduler (0015). Both designs were deleted on 2026-12-21, and the owner decided the
stored rows go with them.

This destroys whatever a deployment kept in those tables. Take a database backup
before applying it if there is any chance the rows are wanted.

Every statement is guarded, as the rest of the chain is (see
``toxagent/persistence/migration_helpers.py``): ``0001`` builds its baseline from the
*current* metadata, so a database created after these tables left the metadata reaches
``0004`` and ``0015`` having to create them, and arrives here with them present; a
database that never had them has nothing to drop.

``downgrade`` recreates the tables empty so that the older revisions' own downgrades,
which drop them unconditionally, still run. It does not restore rows.

Revision ID: 0031_drop_unused_kernel_tables
Revises: 0030_session_ai_model
"""
from alembic import op
import sqlalchemy as sa

from toxagent.persistence.migration_helpers import index_exists, table_exists

revision = "0031_drop_unused_kernel_tables"
down_revision = "0030_session_ai_model"
branch_labels = None
depends_on = None

ID = sa.String(40)
JSON = sa.JSON()
TS = sa.DateTime(timezone=True)

#: Children before the table they reference.
_DROP_ORDER = (
    "kernel_transitions",
    "investigation_steps",
    "investigation_plans",
    "case_revisions",
    "cases",
    "concurrency_slots",
)


def upgrade() -> None:
    for table in _DROP_ORDER:
        if table_exists(table):
            op.drop_table(table)


def downgrade() -> None:
    # The shapes 0004 and 0015 created, parents before children.
    if not table_exists("cases"):
        op.create_table(
            "cases", sa.Column("id", ID, primary_key=True),
            sa.Column("session_id", ID, sa.ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False),
            sa.Column("goal", sa.String(64), nullable=False), sa.Column("subject", JSON, nullable=False),
            sa.Column("active_analysis_id", ID, sa.ForeignKey("analysis_snapshots.id")),
            sa.Column("active_plan_id", ID), sa.Column("state", JSON, nullable=False),
            sa.Column("revision", sa.Integer(), nullable=False), sa.Column("revision_reason", sa.Text(), nullable=False),
            sa.Column("created_at", TS, nullable=False), sa.Column("updated_at", TS, nullable=False),
            sa.UniqueConstraint("session_id", "id", name="uq_cases_session_id"),
        )
    if not index_exists("cases", "ix_cases_session_updated"):
        op.create_index("ix_cases_session_updated", "cases", ["session_id", "updated_at"])
    if not table_exists("case_revisions"):
        op.create_table(
            "case_revisions", sa.Column("case_id", ID, sa.ForeignKey("cases.id", ondelete="CASCADE"), primary_key=True),
            sa.Column("revision", sa.Integer(), primary_key=True), sa.Column("reason", sa.Text(), nullable=False),
            sa.Column("state", JSON, nullable=False), sa.Column("created_at", TS, nullable=False),
        )
    if not table_exists("investigation_plans"):
        op.create_table(
            "investigation_plans", sa.Column("id", ID, primary_key=True),
            sa.Column("case_id", ID, sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
            sa.Column("revision", sa.Integer(), nullable=False), sa.Column("reason", sa.Text(), nullable=False),
            sa.Column("created_at", TS, nullable=False),
            sa.UniqueConstraint("case_id", "revision", name="uq_plan_case_revision"),
        )
    if not table_exists("investigation_steps"):
        op.create_table(
            "investigation_steps", sa.Column("id", ID, primary_key=True),
            sa.Column("plan_id", ID, sa.ForeignKey("investigation_plans.id", ondelete="CASCADE"), nullable=False),
            sa.Column("position", sa.Integer(), nullable=False), sa.Column("question", sa.Text(), nullable=False),
            sa.Column("capability", sa.String(64), nullable=False), sa.Column("input_refs", JSON, nullable=False),
            sa.Column("expected_output", sa.Text(), nullable=False), sa.Column("success_condition", sa.Text(), nullable=False),
            sa.Column("case_revision", sa.Integer(), nullable=False), sa.Column("status", sa.String(24), nullable=False),
            sa.Column("output_refs", JSON, nullable=False), sa.Column("failure_reason", sa.Text()),
            sa.UniqueConstraint("plan_id", "position", name="uq_plan_step_position"),
        )
    if not table_exists("kernel_transitions"):
        op.create_table(
            "kernel_transitions", sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("case_id", ID, sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
            sa.Column("state", sa.String(32), nullable=False), sa.Column("detail", sa.Text(), nullable=False, server_default=""),
            sa.Column("occurred_at", TS, nullable=False),
        )
    if not index_exists("kernel_transitions", "ix_kernel_transition_case"):
        op.create_index("ix_kernel_transition_case", "kernel_transitions", ["case_id", "id"])
    if not table_exists("concurrency_slots"):
        op.create_table(
            "concurrency_slots",
            sa.Column("scope", sa.String(16), nullable=False),
            sa.Column("scope_key", sa.String(128), nullable=False),
            sa.Column("slot_index", sa.Integer, nullable=False),
            sa.Column("run_id", sa.String(40), nullable=False),
            sa.Column("worker_id", sa.String(64), nullable=False),
            sa.Column("expires_at", TS, nullable=False),
            sa.Column("acquired_at", TS, nullable=False),
            sa.PrimaryKeyConstraint("scope", "scope_key", "slot_index"),
        )
    if not index_exists("concurrency_slots", "ix_concurrency_slots_run"):
        op.create_index("ix_concurrency_slots_run", "concurrency_slots", ["run_id"])
