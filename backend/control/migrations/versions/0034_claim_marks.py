"""Record where an answer places each claim.

``claims.marks``: for a claim placed in the answer's markdown, the spans
(UTF-16 code units, one per placement) of its rendered value. The resolver
measures them as it substitutes the placeholders, so the link from a number on
the page to the claim behind it is a fact the server wrote, not something a
reader recovers by searching the prose for the same digits (audit 2026-12-29,
28 of 482 chips pointed at another field).

NULL for every answer written before this revision: those are shown without
guessing, and a value two fields share is not linked at all.

Revision ID: 0034_claim_marks
Revises: 0033_drop_legacy_runtime_storage
"""
from alembic import op
import sqlalchemy as sa

from toxagent.persistence.migration_helpers import column_exists

revision = "0034_claim_marks"
down_revision = "0033_drop_legacy_runtime_storage"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if not column_exists("claims", "marks"):
        with op.batch_alter_table("claims") as batch:
            batch.add_column(sa.Column("marks", sa.JSON()))


def downgrade() -> None:
    if column_exists("claims", "marks"):
        with op.batch_alter_table("claims") as batch:
            batch.drop_column("marks")
