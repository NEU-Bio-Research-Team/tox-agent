"""The figures drawn beside an answer, as specs.

``answer_figures``: one row per figure a reader sees under an answer. A row
holds a kind and the stored values it is drawn from (observation id and field
path); the server draws it on every read, so no image is stored and no value is
typed in. Changing a figure -- the reader asks for a table instead, or to leave
the neighbours out -- adds a row that supersedes the old one; removing marks it.
Nothing is overwritten: what was shown stays on record.

Revision ID: 0035_answer_figures
Revises: 0034_claim_marks
"""
from alembic import op
import sqlalchemy as sa

from toxagent.persistence.migration_helpers import table_exists

revision = "0035_answer_figures"
down_revision = "0034_claim_marks"
branch_labels = None
depends_on = None

ID = sa.String(40)
JSON = sa.JSON()
TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    if table_exists("answer_figures"):
        return
    op.create_table(
        "answer_figures",
        sa.Column("id", ID, primary_key=True),
        sa.Column("session_id", ID, sa.ForeignKey("sessions.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("answer_id", ID, sa.ForeignKey("answers.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("spec", JSON, nullable=False),
        sa.Column("status", sa.String(12), nullable=False, server_default="active"),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("supersedes_id", ID),
        sa.Column("created_by", sa.String(8), nullable=False),
        sa.Column("created_at", TS, nullable=False),
    )
    op.create_index("ix_answer_figures_answer", "answer_figures", ["answer_id", "created_at"])


def downgrade() -> None:
    op.drop_table("answer_figures")
