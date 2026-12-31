"""Which analysis an assay or standing lookup is about (AG-EVIDENCE).

Shared by the PubChem assay tool and the evidence-standing tool. It is the rule for
turning what a model may name (nothing, or one analysis) and what the run is bound to
into the one structure a lookup is about; a model naming another subject is refused,
because the query's words never change the subject.
"""
from __future__ import annotations

from ...domain.errors import ToolDenied


async def assay_subject(database, context, payload, binding) -> tuple[str | None, str]:
    """The structure an assay lookup is about, and the analysis it belongs to.

    AG-EVIDENCE: a screening subject is looked up by its own ligand -- but only
    when its target is the one this tool serves (the catalog maps KCNH2 to
    hERG). Any other target is a capability the deployment does not have; it
    is never a string handed to the hERG lookup.
    """
    from ...domain.errors import CapabilityUnavailable, InvalidRequest
    from ...domain.subject import SubjectKind
    from ...research import target_catalog

    if binding is not None and binding.kind is SubjectKind.ACTIVITY_SCREENING:
        toxicity = binding.artifact("toxicity_snapshot")
        local = toxicity.local_id if toxicity is not None else None
        if payload.analysis_id and payload.analysis_id != local:
            raise ToolDenied("this run is about another subject", reason="subject_mismatch")
        target = binding.identity.target
        entry = target_catalog.lookup(target.target_id if target else None,
                                      uniprot_id=target.uniprot_id if target else None)
        if entry is None or entry.toxicity_endpoint != payload.target:
            raise CapabilityUnavailable(
                f"Assay activities are served for {payload.target} only; this screening's "
                f"target is {target.target_id if target else 'unknown'}",
                capability="assay_activities_for_target",
                target_catalog=target_catalog.CATALOG_VERSION,
            )
        return payload.analysis_id or local, binding.identity.canonical_smiles
    if binding is not None and payload.analysis_id and payload.analysis_id != binding.analysis_id:
        raise ToolDenied("this run is about another subject", reason="subject_mismatch")
    analysis_id = payload.analysis_id or (binding.analysis_id if binding is not None else None)
    if not analysis_id:
        raise InvalidRequest("name the analysis to look up")
    return analysis_id, ""
