"""What a call's arguments may show on the live log.

The chat's live log is a progress feed, not a transcript of what the model
wrote. A call to ``submit_grounded_answer`` carries the draft's prose in its
arguments, and the call is announced *before* any validator has looked at the
draft; a rejected draft's first 240 characters therefore reached the reader's
screen ahead of the decision on what the product may say (audit 2026-12-29,
P0, 57/57 rejected drafts in the D_on arm).

The rule here is an allow-list in both directions:

* only tools that *read* are previewed, and only through argument names that
  select something (an id, a section, a search query), never through free
  prose a model composed for the reader;
* a tool that submits, reviews or writes the case is announced by name only.

The same projection is applied to events already stored, because the outbox
keeps them forever and a reader who reloads the page gets history, not the
live feed.
"""
from __future__ import annotations

import json
from typing import Any, Final

#: Tools whose call may be previewed. Everything else shows its name only.
PREVIEWABLE_TOOLS: Final[frozenset[str]] = frozenset({
    "get_activity_snapshot", "get_analysis_bundle", "get_analysis_slice",
    "get_artifact_inventory", "get_attribution", "get_evidence_record",
    "get_explanation_package", "get_explanation_slice", "get_or_create_explanation",
    "get_prioritisation_decision", "get_pubchem_bioassays", "get_report_summary",
    "get_scientific_case", "get_screening_state", "read_evidence_text",
    "read_scientific_skill", "read_skill_reference", "resolve_compound_record",
    "run_scientific_procedure", "search_toxicology_evidence",
})

#: Argument names that select what to read. None of them holds model prose
#: meant as an answer, a claim, a hypothesis or a review reason.
SAFE_ARGUMENT_KEYS: Final[frozenset[str]] = frozenset({
    "analysis_id", "screening_id", "evidence_id", "evidence_ids", "section", "task",
    "endpoint", "query", "source_types", "limit", "locators", "kinds", "offset",
    "procedure", "providers", "skill_id", "reference", "fields", "include", "top_k",
    "target", "date_from", "compound_names",
})

#: How much of a call's arguments the chat's live log shows.
ARGUMENTS_PREVIEW_CHARS: Final[int] = 240
_VALUE_CHARS: Final[int] = 120


def _bounded(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= _VALUE_CHARS else value[: _VALUE_CHARS - 1] + "…"
    if isinstance(value, (list, tuple)):
        return [_bounded(item) for item in value[:12]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:_VALUE_CHARS]


def public_arguments_preview(tool_name: str, arguments: dict[str, Any]) -> str | None:
    """A one-line, bounded rendering of what a *reading* call asked for.

    ``None`` for any tool that is not on the list, however harmless its
    arguments look today: a field added later must not become visible by
    accident.
    """
    if tool_name not in PREVIEWABLE_TOOLS or not arguments:
        return None
    safe = {key: _bounded(arguments[key]) for key in sorted(arguments)
            if key in SAFE_ARGUMENT_KEYS and arguments[key] is not None}
    if not safe:
        return None
    try:
        text = json.dumps(safe, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    if len(text) > ARGUMENTS_PREVIEW_CHARS:
        text = text[: ARGUMENTS_PREVIEW_CHARS - 1] + "…"
    return text


def project_stored_preview(tool_name: str, preview: Any) -> str | None:
    """The same rule applied to an event written before it existed.

    A stored preview is either whole JSON or a truncated prefix of it. For a
    tool on the list the arguments were selectors to begin with, so a prefix
    is kept; a whole object is re-filtered by key anyway. For any other tool
    the stored text is discarded: it may begin with a draft.
    """
    if not isinstance(preview, str) or tool_name not in PREVIEWABLE_TOOLS:
        return None
    try:
        parsed = json.loads(preview)
    except ValueError:
        return preview
    if not isinstance(parsed, dict):
        return None
    safe = {key: _bounded(value) for key, value in sorted(parsed.items())
            if key in SAFE_ARGUMENT_KEYS and value is not None}
    return json.dumps(safe, ensure_ascii=False, sort_keys=True) if safe else None
