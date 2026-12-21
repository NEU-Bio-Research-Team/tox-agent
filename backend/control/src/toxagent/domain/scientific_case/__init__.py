"""ScientificCaseV1: the durable record of one investigation, across turns.

RETHINK §3.1 and §4.4 step 1. ``DecisionSupportStateV1`` records what *one run*
set out to establish; it ends with the run. A researcher's question does not:
they come back with an assay result, the compound's exposure, a second paper.
This is the state that survives — the decision question, the competing
hypotheses and what would refute each, a ledger of evidence for and against, a
ledger of what is still unknown, why the agent did what it did, and the
conclusion it could support so far.

Rules that make it a research record rather than a transcript:

* **Append-only.** A case is the fold of its updates (``replay``). Nothing is
  overwritten; a hypothesis that was supported and later refuted keeps both
  updates in the log, with the run that made each.
* **Evidence is an artifact, never prose.** A ledger entry names a source the
  session really has (an observation, an evidence record, a report, or context
  the user supplied). There is no ``agent_synthesis`` source class here: an
  inference is a hypothesis, not evidence for one (RETHINK §4.3, last
  paragraph).
* **A status needs its evidence.** A hypothesis is ``supported`` or
  ``refuted`` only with a ledger entry of that stance behind it, and a
  conclusion line the case can say must name the entries it rests on.
* **Ref coverage is not quality coverage.** ``coverage`` reports how many
  hypotheses have *any* source separately from how many have direct,
  independent evidence and how many had counter-evidence considered. It is
  never folded into one number.

Ids inside a case are short and server-issued (``h1``, ``e3``, ``u2``); the
model never names one that does not exist. Every transition is a pure function,
so a case can be rebuilt and tested without a database.

Split by role: ``model`` (the case and its entries), ``operations`` (the
closed set of updates and ``apply``/``replay``), ``updates`` (updates derived
from an accepted answer or its citations), ``dossier`` and ``changes`` (read
models). Every name is re-exported here.
"""
from __future__ import annotations

from .changes import (  # noqa: F401
    CHANGES_SCHEMA_VERSION,
    RunNotInCase,
    run_changes,
)
from .dependencies import (  # noqa: F401
    CLAIM_NEEDS_REASSESSMENT,
    CLAIM_PROPOSED,
    CLAIM_REF_SCHEME,
    CLAIM_RELEASED,
    CLAIM_RETRACTED,
    CLAIM_STATUSES,
    ClaimImpact,
    DerivedClaim,
    Impact,
    Justification,
    affected,
    apply_change,
    claim_ref,
    cycles,
    is_claim_ref,
    needs_reassessment,
    referenced_claim_id,
    unresolved_references,
)
from .dossier import (  # noqa: F401
    checkpoint_summary,
    compile_dossier,
)
from .model import (  # noqa: F401
    CONCLUSION_PROPOSED,
    CONCLUSION_RELEASED,
    DOSSIER_SCHEMA_VERSION,
    INDEPENDENT_SOURCES,
    MAX_ACTIONS,
    MAX_CONTEXT,
    MAX_DERIVED_CLAIMS,
    MAX_EVIDENCE,
    MAX_HYPOTHESES,
    MAX_NEXT_TESTS,
    MAX_TEXT,
    MAX_UNCERTAINTIES,
    REF_KIND,
    SCHEMA_VERSION,
    Action,
    ActionDecision,
    Actor,
    CaseStatus,
    CaseUpdate,
    Conclusion,
    ConclusionLine,
    ContextItem,
    DataScope,
    Directness,
    EvidenceEntry,
    Hypothesis,
    HypothesisKind,
    HypothesisStatus,
    InvalidCaseUpdate,
    NextTest,
    RunRecord,
    ScientificCaseV1,
    Severity,
    SourceClass,
    Stance,
    Uncertainty,
    UncertaintyKind,
    _values,
    subject_key,
)
from .operations import (  # noqa: F401
    _OPS,
    MODEL_OPS,
    SCOPE_KEYS,
    _add_context,
    _add_hypothesis,
    _attach_run,
    _choice,
    _close,
    _finish_run,
    _known_ids,
    _next_local_id,
    _open,
    _promote_conclusion,
    _propose_next_test,
    _reassess_claims,
    _record_action,
    _record_derived_claim,
    _record_evidence,
    _record_uncertainty,
    _resolve_uncertainty,
    _revise_hypothesis,
    _run_id,
    _scope,
    _set_conclusion,
    _set_question,
    _set_scope,
    _text,
    _texts,
    apply,
    parse_ref,
    replay,
    verification_for,
)
from .updates import (  # noqa: F401
    _DIRECTNESS_BY_RELATION,
    _STANCE_BY_RELATION,
    RELATION_SCOPE_AXES,
    updates_from_answer,
    updates_from_citations,
)
from .values import (  # noqa: F401
    DEFAULT_VERIFICATION,
    VALUE_REF_SCHEME,
    ValueVersion,
    VerificationStatus,
    current_values,
    is_value_ref,
    iter_history,
    resolve_value_ref,
    value_versions,
    version_for_item,
)
