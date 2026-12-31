"""Skill drafts awaiting expert review.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any

from .common import _Open, _Response


class SkillDraftAuthor(_Open):
    actor: str
    subject_id: str
    session_id: str | None
    run_id: str | None


class SkillDraftReview(_Open):
    reviewer: str
    decision: str
    note: str
    at: str


class SkillDraft(_Open):
    """A proposed skill package awaiting expert review; never active until promoted."""

    draft_id: str
    skill_id: str
    version: str
    status: str
    author: SkillDraftAuthor
    rationale: str
    manifest: dict[str, Any]
    content_sha256: str
    catalog_sha256: str
    review: SkillDraftReview | None
    created_at: str
    updated_at: str
    skill_md: str | None = None
    references: dict[str, Any] | None = None


class SkillDraftList(_Response):
    drafts: list[SkillDraft]


class SkillDraftPackage(_Response):
    """An approved draft as files, the input to ``scripts/promote_skill_draft.py``."""

    draft_id: str
    skill_id: str
    version: str
    review: SkillDraftReview | None
    files: dict[str, str]
    package_sha256: str
