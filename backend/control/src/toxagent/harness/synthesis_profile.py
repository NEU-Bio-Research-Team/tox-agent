"""The instructions for the one LLM boundary in an orchestrated report (PR-12, PR-16).

The stage handlers have already gathered the context, computed the explanations
and run the searches by the time anything is dispatched, so the synthesis turn
gets only what synthesis needs: its own short brief, and the shared reference on
how a finding may be worded. The brief states the source hierarchy in terms of
the fact bundle, because the turn has one tool and no reads.

Composition and hashing follow ``report_profile``: same separator, same
per-file hashes, recorded in the build's instruction manifest.
"""
from __future__ import annotations

from pathlib import Path

from ..domain.provenance import content_sha256
from .report_profile import _SEPARATOR, ComposedProfile, ProfileUnavailable, _read

PROFILE_NAME = "report_synthesis"

#: Shared with the report-build profile rather than copied, so a wording rule
#: cannot be fixed in one and left stale in the other.
SHARED_REFERENCES: tuple[str, ...] = (
    "report_build/references/wording-and-safety-policy.md",
)


def compose_synthesis_profile(profiles_dir: Path) -> ComposedProfile:
    root = Path(profiles_dir)
    if not (root / PROFILE_NAME).is_dir():
        raise ProfileUnavailable(f"no {PROFILE_NAME} profile directory at {root / PROFILE_NAME}")
    hashes: dict[str, str] = {}
    parts = [_read(root, f"{PROFILE_NAME}/AGENTS.md", hashes)]
    for relative in SHARED_REFERENCES:
        parts.append(f"# Reference: {Path(relative).stem}\n\n{_read(root, relative, hashes)}")
    instructions = _SEPARATOR.join(parts)
    return ComposedProfile(
        profile=PROFILE_NAME,
        instructions=instructions,
        file_hashes=hashes,
        content_sha256=content_sha256(instructions),
        skills=(),
    )
