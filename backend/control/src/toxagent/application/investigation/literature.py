"""Evidence coverage for the literature route. Never an alternative reviewer.

The server can tell whether a passage reached the model and whether two ids
point to one document. It cannot infer that the documents agree, are independent
experiments, or even answer the question. Those are still claims to review.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ...domain.decision_state import DecisionSupportStateV1
from ...domain.errors import Violation
from ...domain.evidence import EvidenceRecord
from ...research.interfaces import SearchHit
from ...research.measurement import is_measured_value
from ...research.text_access import TextAccess, access_of
from ...validation.answer.draft_wire import GroundedAnswerDraftV2
from .effort import stall_limit


@dataclass(frozen=True)
class ResearchGap:
    violation: Violation
    retry: bool
    #: A single finding may still be reviewed, but it is not a synthesis.
    limited_scope: bool = False


def has_excerpt(record: EvidenceRecord | SearchHit) -> bool:
    """A web engine's snippet is not the underlying page. A field mask
    must never hide the page_read flag and accidentally upgrade a snippet."""
    return bool((record.abstract_or_excerpt or "").strip()
                and (record.normalized_facts or {}).get("page_read") is not False)


def _documents(records: list[EvidenceRecord]) -> int:
    """Count documents, not rows, pages or repeated reads. Collapse a shared
    DOI, PMID, PMCID or URL even when one copy has fewer identifiers."""
    groups: list[set[str]] = []
    for record in records:
        keys = {f"{name}:{value.strip().casefold()}" for name, value in
                record.identifier.to_dict().items() if value and name in ("doi", "pmid", "pmcid")}
        if record.canonical_url:
            keys.add("url:" + record.canonical_url.split("#", 1)[0])
        if not keys:
            keys.add(record.dedupe_key)
        separate = []
        for group in groups:
            if group & keys:
                keys |= group
            else:
                separate.append(group)
        groups = [*separate, keys]
    return len(groups)


def check_draft(
    draft: GroundedAnswerDraftV2, *, state: DecisionSupportStateV1,
    evidence: Mapping[str, EvidenceRecord], generation: int, repairing: bool,
) -> ResearchGap | None:
    """One directed acquisition correction at most, never a second research
    loop in semantic repair. Existing citation, locator and scope checks still run."""
    budget = state.budget_snapshot
    literature = budget.get("literature_only")
    deep = budget.get("research_effort") == "deep"
    if not literature and not deep:
        return None
    actions = state.goal_contract.get("admissible_actions", ())
    usage = state.usage
    stop = getattr(draft, "stop", None)
    limited = stop is not None and stop.reason in (
        "sources_do_not_resolve", "needs_user_input", "budget_reached",
    )
    can_correct = generation == 1 and not repairing
    can_search = ("search_toxicology_evidence" in actions
                  and usage.get("searches", 0) < budget.get("max_searches", 0)
                  and usage.get("searches_without_gain", 0) < stall_limit(budget)
                  and not state.access_failures)
    can_read = ("get_evidence_record" in actions
                and usage.get("record_reads", 0) < budget.get("max_evidence_reads", 0))
    can_open = ("read_evidence_text" in actions
                and usage.get("full_text_reads", 0) < budget.get("max_full_text_reads", 0))
    other_leads = can_read and any(
        ref.removeprefix("evidence:") not in evidence for ref in state.found_refs
    )
    cited: dict[str, EvidenceRecord] = {}
    for index, claim in enumerate(draft.claims):
        if literature and (claim.observation_id or claim.kind in ("numeric", "classification", "comparison")):
            return ResearchGap(Violation(
                "literature_subject_missing",
                "This turn has no bound prediction. Cite scientific claims from the records read.",
                path=f"claims[{index}]",
            ), retry=can_correct)
        if claim.kind != "scientific":
            continue
        quoted = {s.evidence_id for s in getattr(claim, "evidence_spans", ())}
        if literature:
            for span in getattr(claim, "evidence_spans", ()):
                shown = state.shown_passages.get(span.evidence_id, ())
                # A table row includes its individual cells.
                if span.locator not in shown and span.locator.partition("/cell:")[0] not in shown:
                    return ResearchGap(Violation(
                        "evidence_span_not_shown",
                        "Quote only a locator returned to this run. Read that passage or remove the span.",
                        path=f"claims[{index}].evidence_spans", actual=span.locator,
                    ), retry=can_correct)
        for identifier in claim.citation_ids:
            record = evidence.get(identifier)
            if not record or not record.is_citable:
                # Invented or cross-session ids are for the normal validator.
                continue
            access = state.evidence_access.get(identifier, ())
            if "record" in access or ("passage" in access and identifier in quoted):
                cited[identifier] = record
            elif literature:
                excerpt = has_excerpt(record) or is_measured_value(record.normalized_facts)
                can_fetch = (can_open and "unavailable" not in access and
                             access_of(record.normalized_facts) in (
                                 TextAccess.FULL_TEXT_AVAILABLE, TextAccess.FULL_TEXT_RETRIEVED))
                remedy = (
                    "Read abstract_or_excerpt or normalized_facts." if excerpt and can_read else
                    "Use read_evidence_text with contains and cite a returned locator in evidence_spans."
                    if can_fetch or "passage" in access else "Use a different readable source."
                )
                return ResearchGap(Violation(
                    "evidence_content_missing",
                    f"A title, search snippet or unread record is not support. {remedy} "
                    "If unavailable, remove the claim; do not infer absence.",
                    path=f"claims[{index}].citation_ids", actual=identifier,
                ), retry=can_correct and (can_fetch or (can_read and excerpt) or "passage" in access
                                          or other_leads or len(evidence) > 1))

    if literature and not cited:
        # In particular, no prose-only escape from a blocked scientific claim.
        # A genuine abstention becomes a server-authored account of coverage.
        return ResearchGap(Violation(
            "literature_no_grounded_claim",
            "Read a relevant source and submit its supported statement as a scientific claim. "
            "If nothing can be supported, use claims=[] and stop.reason=sources_do_not_resolve.",
            path="claims",
        ), retry=can_correct and not limited and (
            bool(state.evidence_access) or (can_read and bool(state.found_refs))
            or (can_search and not usage.get("searches_completed"))))

    if deep and cited and _documents(list(cited.values())) < 2:
        retry = can_correct and not limited and (can_search or other_leads)
        return ResearchGap(Violation(
            "research_corroboration_missing",
            "This synthesis cites fewer than two distinct documents. Check a separate source "
            "for contrary evidence; read it before citing. If none is suitable, retain only "
            "the supported finding, explain that limit and use stop.reason=sources_do_not_resolve.",
            path="claims",
        ), retry=retry, limited_scope=not retry)
    return None


def scope_note(language: str) -> str:
    if language == "vi":
        return ("Giới hạn: phần đối chiếu chỉ dựa trên một tài liệu đã đọc. "
                "Chưa có nguồn khác để kiểm chứng chéo.")
    return ("Scope: this assessment cites only one distinct document. "
            "It has not been corroborated by another source.")


def summary(state: DecisionSupportStateV1) -> dict[str, Any]:
    """Only server counters, never a draft sentence, title or search query."""
    opened = list(state.evidence_access.values())
    return {
        "effort": state.budget_snapshot.get("research_effort"),
        "searches": state.usage.get("searches_completed", 0),
        "local_searches": state.usage.get("local_searches", 0),
        "found": len(state.found_refs),
        "opened": len(opened),
        "with_content": sum("record" in v or "passage" in v for v in opened),
        "with_passages": sum("passage" in v for v in opened),
        "access_failed": bool(state.access_failures or any("unavailable" in v for v in opened)),
        "corroboration_limited": bool(state.answer_basis.get("uncorroborated")),
        "model_limit_reached": bool(state.usage.get("model_limit_reached")),
    }


def coverage_message(stats: Mapping[str, Any], language: str) -> str:
    """The next useful step when a literature answer cannot be released."""
    vi = language == "vi"
    lines = [
        ("Chưa đủ căn cứ để trả lời câu hỏi này." if vi else
         "There is not enough verified support to answer this question."),
        (("Lượt tìm tài liệu hoàn tất: {searches}; tra kho nội bộ: {local_searches}. "
          "Đã mở {opened} bản ghi khác nhau, trong đó {with_content} bản ghi có nội dung "
          "đọc được và {with_passages} bản ghi có đoạn toàn văn đã đọc.") if vi else
         ("Completed literature searches: {searches}; local searches: {local_searches}. "
          "Distinct records opened: {opened}; with readable content: {with_content}; "
          "with full-text passages read: {with_passages}.")).format(**stats),
    ]
    if stats.get("model_limit_reached"):
        lines.append("Đã hết ngân sách của lượt nghiên cứu trước khi nhận được bản trả lời hợp lệ."
                     if vi else "The investigation reached its limit before submitting a valid answer.")
    if stats["access_failed"]:
        lines.append("Không truy cập được một phần nguồn. Có thể thử lại hoặc đưa DOI của bài cần kiểm tra."
                     if vi else "Some sources could not be accessed. Retry or provide a specific DOI.")
    elif stats["opened"] and not stats["with_content"]:
        lines.append("Chỉ có thông tin thư mục hoặc trích đoạn tìm kiếm. Tiêu đề không đủ để kết luận bài báo có hay "
                     "không ghi nhận hiện tượng bạn hỏi." if vi else
                     "Only metadata or search snippets were read. A title cannot establish what the study found.")
    elif stats["found"] and not stats["opened"]:
        lines.append("Có kết quả tìm kiếm nhưng chưa đọc được bản ghi nào để kiểm chứng." if vi else
                     "There were search hits, but no record was opened for verification.")
    if not stats["access_failed"]:
        lines.append("Bạn có thể nêu rõ bối cảnh, phương pháp hoặc DOI để thu hẹp lần tra cứu tiếp theo."
                     if vi else "Specify the setting, method or DOI to narrow the next search.")
    return "\n\n".join(lines)
