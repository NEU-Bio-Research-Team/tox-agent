"""Module-level helpers the gateway class and its mixins share."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Mapping

from ....domain.errors import ToxAgentError, Violation
from ....report.renderers import (
    HTML_RENDERER_VERSION,
    MARKDOWN_BUNDLE_RENDERER_VERSION,
    MARKDOWN_RENDERER_VERSION,
    PDF_RENDERER_VERSION,
    render_html,
    render_markdown,
    render_markdown_bundle,
    render_pdf,
)

log = logging.getLogger("toxagent.report")






WORKING_DRAFT_SHA_KEY = "working_report_draft_sha256"


#: Formats this deployment can actually produce. A requested format outside
#: this set becomes a recorded rendering failure, never a silently missing file.
RENDERERS: Mapping[str, tuple[str, str, Any]] = {
    "markdown": ("text/markdown; charset=utf-8", MARKDOWN_RENDERER_VERSION, render_markdown),
    "markdown_bundle": (
        "application/zip", MARKDOWN_BUNDLE_RENDERER_VERSION, render_markdown_bundle,
    ),
    "html": ("text/html; charset=utf-8", HTML_RENDERER_VERSION, render_html),
    "pdf": ("application/pdf", PDF_RENDERER_VERSION, render_pdf),
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ReportValidationFailed(ToxAgentError):
    """A correctable rejection. Carries the typed violations the next attempt
    must fix, and how many attempts remain."""

    code = "report_validation_failed"
    http_status = 422

    def __init__(
        self, message: str, *, violations: list[Violation], attempts_remaining: int
    ) -> None:
        super().__init__(
            message,
            violations=[v.to_dict() for v in violations],
            attempts_remaining=attempts_remaining,
        )
        self.violations = violations
        self.attempts_remaining = attempts_remaining


