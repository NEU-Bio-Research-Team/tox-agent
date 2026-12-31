"""What a run is asked to do: the input a handler executes with.

Kept out of ``scheduler.py`` because it is a plain description of a request, read by
the scheduler (which queues and recovers runs), the envelope codec (which writes it to
the job row so another process can finish the run) and every handler. When it lived
in the scheduler the codec had to import it back from there inside a function; both
now import it from here. ``scheduler.RunContext`` still resolves, so existing imports
keep working.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ...domain.run import Intent
from ..policy import Actor


@dataclass(frozen=True)
class RunContext:
    actor: Actor
    session_id: str
    run_id: str
    intent: Intent
    text: str = ""
    smiles: str | None = None
    batch_smiles: tuple[str, ...] = ()
    endpoints: tuple[str, ...] | None = None
    model_selection: Mapping[str, str] | None = None
    #: The workspace model the user picked for the session; None: the default.
    ai_model_id: str | None = None
    threshold_overrides: Mapping[str, Any] | None = None
    explanation_mode: str = "on_demand"
    explanation_targets: tuple[tuple[str, str | None], ...] = ()
    analysis_id: str | None = None
    needs_snapshot_first: bool = False
    language: str = "en"
    #: remaining-plan W4-07: the uploaded image's bytes now live in the
    #: object store, addressed by this attachment row — never carried here
    #: in memory. RecognizeStructure reads them back through
    #: AttachmentStore + ObjectStore, scoped to this same actor, so a
    #: recovery run (a fresh RunContext, same attachment_id) can still reach
    #: them after a control-plane restart, unlike the old in-memory bytes.
    attachment_id: str | None = None
    report_language: str = "en"
    report_audience: str = "technical_r_and_d"
    include_external_evidence: bool = True
    report_output_formats: tuple[str, ...] = ("markdown", "html")
    report_build_id: str | None = None
    #: #44 (subject_binding_v1): the RunSubjectBinding fixed when the message
    #: was accepted, as its wire dict. ``None`` for a run admitted without one.
    subject: Mapping[str, Any] | None = None
