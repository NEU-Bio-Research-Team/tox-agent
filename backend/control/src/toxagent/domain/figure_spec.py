"""What a figure beside an answer is allowed to be asked for (M1 / M3).

A figure is a *spec*: a kind and the stored values it is drawn from. The server
draws it. Nothing in a spec is a number, a URL, an image or a piece of SVG, so
the model -- or a reader typing into the conversation -- can choose *what to
show* but not *what the data says*: every mark traces to an observation and a
field path the server resolves and checks against the answer that carries it.

Kinds and what each needs:

``score_bar``
    A model score against its threshold. ``endpoint`` (and ``task`` for Tox21);
    the prediction observation is the one the answer cites.
``evidence_table``
    The independent-evidence check's sources as a table: the same values as the
    strip, for a reader who wants rows. Needs the check's observation.
``hypothesis_map``
    The reasoning behind a compound with no measurement of its own: facts,
    principles, hypotheses and gaps as typed nodes. Needs the id of a stored
    theory brief.
``source_figure``
    A figure from a paper, by the id of a stored asset whose rights allow it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Mapping

KIND_SCORE_BAR: Final = "score_bar"
KIND_EVIDENCE_TABLE: Final = "evidence_table"
KIND_HYPOTHESIS_MAP: Final = "hypothesis_map"
KIND_SOURCE_FIGURE: Final = "source_figure"
#: Not a figure: a request not to show one of the independent-evidence check's own
#: figures ("bỏ phần chất gần giống"). Removing the request shows it again.
KIND_HIDE: Final = "hide_figure"

KINDS: Final[tuple[str, ...]] = (
    KIND_SCORE_BAR, KIND_EVIDENCE_TABLE, KIND_HYPOTHESIS_MAP, KIND_SOURCE_FIGURE, KIND_HIDE,
)

#: What a reader may ask to be left out, and what each is called in a spec.
HIDEABLE: Final = ("ladder_status", "standing_strip", "neighbour_panel")
#: The kinds a reader may create; the brief's diagram is drawn from the stored brief.
CREATABLE: Final = (KIND_SCORE_BAR, KIND_EVIDENCE_TABLE, KIND_SOURCE_FIGURE, KIND_HIDE)

#: The spec keys each kind may carry, and which are required. A key outside the
#: list is refused, so a spec cannot smuggle in a value or a link.
_KEYS: Final[dict[str, tuple[frozenset[str], frozenset[str]]]] = {
    KIND_SCORE_BAR: (frozenset({"endpoint", "task", "observation_id"}), frozenset({"endpoint"})),
    KIND_EVIDENCE_TABLE: (frozenset({"observation_id"}), frozenset()),
    KIND_HYPOTHESIS_MAP: (frozenset({"brief_id"}), frozenset({"brief_id"})),
    KIND_SOURCE_FIGURE: (frozenset({"asset_ref"}), frozenset({"asset_ref"})),
    KIND_HIDE: (frozenset({"target"}), frozenset({"target"})),
}
_ENDPOINTS: Final = frozenset({"herg", "clintox", "tox21"})


class InvalidFigureSpec(ValueError):
    """The spec asks for something a figure may not be."""


def validate(kind: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """The spec as stored: only its allowed keys, every one a short string."""
    if kind not in _KEYS:
        raise InvalidFigureSpec(f"no figure of kind {kind!r}; the kinds are {', '.join(KINDS)}")
    allowed, required = _KEYS[kind]
    extra = sorted(set(spec) - allowed)
    if extra:
        raise InvalidFigureSpec(f"a {kind} spec takes {sorted(allowed)}; not {extra}")
    missing = sorted(required - set(spec))
    if missing:
        raise InvalidFigureSpec(f"a {kind} spec needs {missing}")
    clean: dict[str, Any] = {}
    for key, value in spec.items():
        if value is None:
            continue
        if not isinstance(value, str) or not value or len(value) > 80:
            raise InvalidFigureSpec(f"{key} must be a short identifier, not {type(value).__name__}")
        clean[key] = value
    if kind == KIND_HIDE and clean["target"] not in HIDEABLE:
        raise InvalidFigureSpec(f"only {list(HIDEABLE)} can be hidden")
    if kind == KIND_SCORE_BAR:
        if clean["endpoint"] not in _ENDPOINTS:
            raise InvalidFigureSpec(f"endpoint must be one of {sorted(_ENDPOINTS)}")
        if clean["endpoint"] == "tox21" and "task" not in clean:
            raise InvalidFigureSpec("a Tox21 score bar names its task")
    return clean


@dataclass(frozen=True, slots=True)
class FigureSpec:
    figure_id: str
    answer_id: str
    kind: str
    spec: Mapping[str, Any]
    revision: int = 1
    created_by: str = "server"
    supersedes_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"figure_id": self.figure_id, "answer_id": self.answer_id, "kind": self.kind,
                "spec": dict(self.spec), "revision": self.revision,
                "created_by": self.created_by, "supersedes_id": self.supersedes_id}
