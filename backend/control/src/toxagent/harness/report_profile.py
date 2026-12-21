"""What a composed instruction profile is, and how its files are read and hashed.

Spec sections 6 and 7. Skills here are versioned instruction packages, not
runtime permissions — the deployed OpenCode profile denies the runtime ``skill``
tool along with everything else, so nothing is "loaded" by a model at run time.
This module reads the packages off disk, composes them into one system prompt
before dispatch, and records each file's hash.

The hashing is the point. "Which instructions produced this report" has to be
answerable six months later from the runtime manifest, not from whatever
happens to be on a worker's disk today. A changed SKILL.md changes the manifest
hash, and the audit says so.

Composition is deterministic: files are read in a declared order, joined with a
fixed separator, and the ``profile.json`` skill list is the order. Two processes
composing the same directory produce byte-identical output and the same hash.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..domain.provenance import content_sha256

PROFILE_NAME = "report_build"

#: Separator between composed parts. Fixed, and part of the hashed content:
#: changing it changes every manifest, which is correct — it changes the prompt.
_SEPARATOR = "\n\n---\n\n"


class ProfileUnavailable(FileNotFoundError):
    """The profile directory is missing or incomplete.

    Raised rather than degraded: dispatching a report build with silently
    missing instructions would produce a report whose manifest claims rules the
    model was never given.
    """


@dataclass(frozen=True)
class ComposedProfile:
    """The instructions for one dispatch, plus what they were made of."""

    profile: str
    instructions: str
    #: relative path -> sha256 of that file's bytes. Recorded in the runtime
    #: manifest so a report can be traced to the exact instruction set.
    file_hashes: Mapping[str, str]
    #: sha256 over the composed text. One value the manifest can compare.
    content_sha256: str
    skills: tuple[str, ...]
    #: Each skill's catalog pin (id, version, content hash), W9-10.
    skill_pins: tuple[Mapping[str, str], ...] = ()

    def manifest(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "instructions_sha256": self.content_sha256,
            "skills": list(self.skills),
            "skill_pins": [dict(pin) for pin in self.skill_pins],
            "files": dict(sorted(self.file_hashes.items())),
        }


def _read(root: Path, relative: str, hashes: dict[str, str]) -> str:
    path = root / relative
    if not path.is_file():
        raise ProfileUnavailable(f"{relative} is missing from the {PROFILE_NAME} profile")
    text = path.read_text(encoding="utf-8")
    hashes[relative] = content_sha256(text)
    return text.strip()
