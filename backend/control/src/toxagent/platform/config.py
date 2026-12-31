"""Runtime configuration.

The one module that reads the environment. Everything else receives resolved
values, so no code path can invent a default halfway down a call stack — the
failure mode that left the predictor's predecessor with five different clinical
thresholds in five different files.

Operational numbers (timeouts, caps) are versioned config, not scientific
semantics: changing one changes cost and latency, never what a prediction means.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The installed ``toxagent`` package. Anything shipped *with* the code —
#: agent profiles, prompts, the predictor contract snapshot — resolves from
#: here, so a source checkout, a wheel and the image all find one copy at one
#: path. The predecessor derived these from the repository layout, which made
#: ``pip install .`` a different program from ``pip install -e .``.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
#: The service directory (``backend/control`` in a checkout, ``/app`` in the
#: image): where *mutable* state lives. Never use it to find shipped files —
#: a non-editable install has no service directory at all.
SERVICE_ROOT = PACKAGE_ROOT.parent.parent


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


#: Versioned run budgets (#46). A study runs every arm under one named preset
#: so its budget is a recorded fact, not whatever the environment happened to
#: say; an explicitly set variable still wins, and is visible in the
#: effective product. ``investigator-pilot-v1`` is the pilot's starting point
#: from the 20/10 proposal (360 s, 20 tool calls, 3 searches, 8 records, one
#: repair), not a tuned configuration: it is to be revised on dev after the
#: pilot and locked before test.
RUN_BUDGET_PRESETS: dict[str, dict[str, Any]] = {
    "investigator-pilot-v1": {
        "run_deadline_s": 360,
        "turn_deadline_s": 360,
        "max_tool_calls": 20,
        "max_searches": 3,
        "max_evidence_reads": 8,
        "max_full_text_reads": 4,
        "max_repairs": 1,
        # 20 read/action calls; the submissions are exempt. Kept as it was,
        # and named, so it is never confused with v2's total.
        "call_accounting": "action-read-ceiling-v1",
    },
    #: #46: the proposal's 20 tool calls *in total* -- case, skills, reads,
    #: searches, candidates and reviewer submissions all count -- with six of
    #: them reserved for the submissions (initial/correction, review, repair,
    #: correction, review again) so acquisition cannot spend them; one root
    #: deadline, of which the review and repair are guaranteed the last 120 s;
    #: invalid and denied calls capped separately so they are never free; and
    #: token limits declared as observed only, since no runtime enforces them.
    "investigator-pilot-v2": {
        "run_deadline_s": 360,
        "turn_deadline_s": 360,
        "max_tool_calls": 20,
        "max_searches": 3,
        "max_evidence_reads": 8,
        "max_full_text_reads": 4,
        "max_repairs": 1,
        "max_hard_submissions_per_phase": 2,
        "reserved_submission_slots": 6,
        "max_invalid_calls": 6,
        "review_reserve_s": 120,
        "call_accounting": "total-logical-invocations-v2",
    },
}

#: How a preset counts tool calls.
TOTAL_CALL_ACCOUNTING = "total-logical-invocations-v2"


#: #47: how a decision-support answer is published. ``legacy`` is the
#: default and keeps the pre-policy gate (an unresolved review is still released,
#: labelled; no run result is recorded);
#: ``strict-reviewed-v1`` publishes only what the review cleared and records a
#: run result for every run (``partially_supported`` does not block: the study
#: protocol's policy); ``strict-reviewed-v2`` is the same with ``partially_supported``
#: blocking too, for public decision support; ``hard-only-v1`` is the declared
#: no-review ablation. A study runs every arm under v1 or hard-only-v1.
RELEASE_POLICIES: tuple[str, ...] = (
    "legacy", "strict-reviewed-v1", "strict-reviewed-v2", "hard-only-v1",
)


def release_policy() -> str:
    """The policy this deployment publishes under (TOXAGENT_RELEASE_POLICY)."""
    name = _env("TOXAGENT_RELEASE_POLICY") or "legacy"
    if name not in RELEASE_POLICIES:
        raise ValueError(f"TOXAGENT_RELEASE_POLICY={name!r} is not one of {RELEASE_POLICIES}")
    return name


def total_call_accounting() -> bool:
    """Whether the preset in force counts every logical tool call (v2)."""
    return run_budget_preset()[1].get("call_accounting") == TOTAL_CALL_ACCOUNTING


def run_budget_preset() -> tuple[str | None, dict[str, Any]]:
    """The preset this deployment runs under (TOXAGENT_RUN_BUDGET_PRESET), if any."""
    name = _env("TOXAGENT_RUN_BUDGET_PRESET")
    if not name:
        return None, {}
    if name not in RUN_BUDGET_PRESETS:
        raise ValueError(
            f"TOXAGENT_RUN_BUDGET_PRESET={name!r} is not one of {sorted(RUN_BUDGET_PRESETS)}"
        )
    return name, RUN_BUDGET_PRESETS[name]


def _int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _env(name)
    return tuple(p.strip() for p in raw.split(",") if p.strip()) if raw else default


@dataclass(frozen=True)
class PredictorSettings:
    base_url: str = "http://127.0.0.1:8080"
    #: Stable identifier for *which* predictor deployment answered. Recorded in
    #: every snapshot; a URL alone would not survive a DNS change.
    base_url_id: str = "toxpred-local"
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 120.0
    attribution_read_timeout_s: float = 180.0
    max_batch_size: int = 256

    @classmethod
    def from_env(cls) -> "PredictorSettings":
        return cls(
            base_url=_env("TOXAGENT_PREDICTOR_URL", cls.base_url).rstrip("/"),
            base_url_id=_env("TOXAGENT_PREDICTOR_ID", cls.base_url_id),
            connect_timeout_s=_float("TOXAGENT_PREDICTOR_CONNECT_TIMEOUT", cls.connect_timeout_s),
            read_timeout_s=_float("TOXAGENT_PREDICTOR_READ_TIMEOUT", cls.read_timeout_s),
            attribution_read_timeout_s=_float(
                "TOXAGENT_PREDICTOR_ATTRIBUTION_TIMEOUT", cls.attribution_read_timeout_s
            ),
            max_batch_size=_int("TOXAGENT_PREDICTOR_MAX_BATCH", cls.max_batch_size),
        )


@dataclass(frozen=True)
class PredictSettings:
    """Abuse control for the stateless ``/v1/predict*`` routes.

    The session path's concurrent-run guard
    (``PolicySettings.max_concurrent_runs_per_session``) does not cover these
    routes; without a cap they are a direct amplification path onto ToxPred.
    This limiter is process-local — a multi-instance deployment gets
    ``N x max_inflight_per_principal`` — and a global limiter is deferred to the
    W9 abuse-controls work.
    """

    #: Per-principal in-flight cap across ``/v1/predict``, ``/v1/predict:batch``,
    #: ``/v1/predict/recognize`` and ``/v1/predict/explain``. A concurrent call
    #: over this returns ``429 provider_rate_limited``.
    max_inflight_per_principal: int = 4

    @classmethod
    def from_env(cls) -> "PredictSettings":
        return cls(
            max_inflight_per_principal=_int(
                "TOXAGENT_PREDICT_MAX_INFLIGHT", cls.max_inflight_per_principal
            ),
        )


@dataclass(frozen=True)
class PolicySettings:
    """Scientific and product policy. DEC-09: threshold overrides are off by
    default and, when enabled, are restricted to an explicit expert role."""

    default_endpoints: tuple[str, ...] = ("herg", "tox21")
    allow_threshold_overrides: bool = False
    threshold_override_roles: tuple[str, ...] = ("expert",)
    #: Who may run toxicity on a candidate the activity policy put in REVIEW or
    #: LOW_PRIORITY. The gate exists to stop work the policy judged unwarranted,
    #: so stepping past it is an authorisation decision about the authenticated
    #: principal, not a reason string a caller or a model can fill in (ADR 0014).
    screening_continuation_roles: tuple[str, ...] = ("expert",)
    max_message_bytes: int = 32_768
    max_batch_size: int = 64
    #: Bounds the upload itself, independent of whether an OCR service is even
    #: configured (see config.OcrSettings) — an oversized image is refused the
    #: same way whether or not the capability behind it exists yet.
    max_image_bytes: int = 5_000_000
    max_concurrent_runs_per_session: int = 1
    #: Bound time spent behind another control-plane instance's short
    #: admission transaction. The caller gets a retryable conflict rather
    #: than accumulating an unbounded request queue on a hot session.
    admission_lock_timeout_ms: int = 1_000
    #: submit_grounded_answer is exempt from this (tools/runner.py); it bounds
    #: only read/search tool calls. A live evidence_research sweep (progress
    #: log §3.13, 2026-09-05) showed the old default of 12 was too small for
    #: its own honest workflow: one search can return up to
    #: ResearchSettings.max_results (10) accepted hits, and a model reading
    #: several of them via get_evidence_record before deciding what to cite —
    #: exactly what plan section 8.4 asks it to do rather than cite from a
    #: search snippet alone — used up the whole budget before it ever reached
    #: submit_grounded_answer, failing the run with no answer at all rather
    #: than a slower but honest one.
    max_tool_calls_per_run: int = 24
    #: A report build's own budget, because it is not the same size of job. The
    #: number above was raised 12 -> 24 when a live evidence_research sweep ran
    #: out of budget before it reached submit_grounded_answer; a report build is
    #: the same lesson at a larger scale, and one number for both was too small
    #: for the larger one.
    #:
    #: An eleven-section report over this deployment's endpoints needs, with no
    #: mistakes and no re-reads: the build context, the analysis bundle, the
    #: compound record, ~4 structural slices plus one per Tox21 assay reported
    #: (12), one explanation package per target (~10), a literature search or
    #: two, and one ``get_evidence_record`` per source it intends to cite —
    #: about 37. A live build (run_947bfb9b, 2026-09-09) hit 40 and had nothing
    #: left, so the single correction attempt it was promised could not be
    #: spent: every read it tried while fixing the draft was budget-denied.
    #:
    #: 80 is that floor with room for the schema mistakes a model actually
    #: makes. It bounds cost as before; it just stops the bound from falling
    #: below the honest workflow.
    max_tool_calls_per_report_build: int = 80
    max_answer_candidates_per_run: int = 2
    run_deadline_s: int = 300
    # Report composition emits an eleven-section structured document. A live
    # build spent only eight seconds in tools but exhausted the old 900-second
    # ceiling while the model repaired the draft. Durable checkpoints make
    # retries cheap; the wider ceiling keeps provider variance from deleting a
    # healthy checkpoint just before its small final submit call.
    report_build_deadline_s: int = 3600
    #: A CPU-bound OCSR forward pass (toxocr/, MolScribe) measured ~1-2s per
    #: image under normal load — comfortably inside run_deadline_s already.
    #: This separate, more generous deadline exists only as a safety margin
    #: against a cold model load or a contended host, not because the model
    #: itself is normally slow.
    structure_recognition_deadline_s: int = 1200
    #: Total wall clock for the explanations of one analysis, across every
    #: requested target (I19). The predictor's own per-request timeout bounds
    #: a single call; nothing bounded eight of them in a row, so a bundle
    #: could run far past the run deadline while every individual request
    #: looked healthy. A target not reached inside this budget is recorded as
    #: a failed explanation with that reason — never as a missing one, and
    #: never as an approximate one.
    explanation_budget_s: float = 120.0

    @classmethod
    def from_env(cls) -> "PolicySettings":
        return cls(
            default_endpoints=_list("TOXAGENT_DEFAULT_ENDPOINTS", cls.default_endpoints),
            allow_threshold_overrides=_bool(
                "TOXAGENT_ALLOW_THRESHOLD_OVERRIDES", cls.allow_threshold_overrides
            ),
            threshold_override_roles=_list(
                "TOXAGENT_THRESHOLD_OVERRIDE_ROLES", cls.threshold_override_roles
            ),
            screening_continuation_roles=_list(
                "TOXAGENT_SCREENING_CONTINUATION_ROLES", cls.screening_continuation_roles
            ),
            max_message_bytes=_int("TOXAGENT_MAX_MESSAGE_BYTES", cls.max_message_bytes),
            max_batch_size=_int("TOXAGENT_MAX_BATCH_SIZE", cls.max_batch_size),
            max_image_bytes=_int("TOXAGENT_MAX_IMAGE_BYTES", cls.max_image_bytes),
            max_concurrent_runs_per_session=_int(
                "TOXAGENT_MAX_CONCURRENT_RUNS", cls.max_concurrent_runs_per_session
            ),
            admission_lock_timeout_ms=_int(
                "TOXAGENT_ADMISSION_LOCK_TIMEOUT_MS", cls.admission_lock_timeout_ms
            ),
            max_tool_calls_per_run=_int(
                "TOXAGENT_MAX_TOOL_CALLS",
                run_budget_preset()[1].get("max_tool_calls", cls.max_tool_calls_per_run),
            ),
            max_tool_calls_per_report_build=_int(
                "TOXAGENT_MAX_TOOL_CALLS_REPORT", cls.max_tool_calls_per_report_build
            ),
            max_answer_candidates_per_run=_int(
                "TOXAGENT_MAX_ANSWER_CANDIDATES", cls.max_answer_candidates_per_run
            ),
            run_deadline_s=_int(
                "TOXAGENT_RUN_DEADLINE_S",
                run_budget_preset()[1].get("run_deadline_s", cls.run_deadline_s),
            ),
            report_build_deadline_s=_int(
                "TOXAGENT_REPORT_BUILD_DEADLINE_S", cls.report_build_deadline_s
            ),
            structure_recognition_deadline_s=_int(
                "TOXAGENT_STRUCTURE_RECOGNITION_DEADLINE_S", cls.structure_recognition_deadline_s
            ),
            explanation_budget_s=float(
                _int("TOXAGENT_EXPLANATION_BUDGET_S", int(cls.explanation_budget_s))
            ),
        )


#: ``none`` is predictor-only; ``in_process`` runs the agent loop in this process
#: on the workspace's model (ADR 0015); ``scripted`` is the deterministic test
#: runtime, injection-only -- setting it here builds nothing.
RUNTIME_KINDS: tuple[str, ...] = ("none", "in_process", "scripted")


@dataclass(frozen=True)
class RuntimeSettings:
    """Which agent runtime this deployment binds, and the model it runs on.

    The model is the workspace's: one provider, one key, set by the operator and
    used for every user's run. ``harness/model_access.py`` turns these into a
    client and says what is missing.
    """

    #: `none`, not `scripted`: a default that names a runtime is a default
    #: that lies about what this process will start.
    kind: str = "none"
    provider_id: str = "scripted"
    model_id: str = "scripted-deterministic"
    llm_api_key: str = field(default="", repr=False)
    #: Required for ``openai_compatible``; otherwise the provider's own endpoint.
    llm_base_url: str = ""
    #: What a session may be set to run on besides ``model_id``.
    llm_allowed_models: tuple[str, ...] = ()
    turn_deadline_s: int = 180
    report_turn_deadline_s: int = 3600
    #: One step is one model request, which may carry several tool calls. The
    #: tool budget (``PolicySettings``) bounds the calls themselves.
    max_steps_qa: int = 32
    max_steps_research: int = 32
    max_steps_report: int = 64
    #: A backstop on one turn's input plus output tokens; 0 turns it off.
    max_tokens_per_turn: int = 1_000_000

    def allowed_models(self) -> tuple[str, ...]:
        """What a session may be set to run on; the default is always one."""
        return tuple(dict.fromkeys(m for m in (self.model_id, *self.llm_allowed_models) if m))

    def resolve_model_id(self, chosen: str | None) -> str:
        """The session's choice while the workspace still allows it, else the
        default: a choice stored before the list changed does not fail the run."""
        return chosen if chosen in self.allowed_models() else self.model_id

    def step_cap(self, intent: str) -> int:
        """The most model requests one turn of ``intent`` may make."""
        if intent == "build_report":
            return self.max_steps_report
        if intent in ("decision_support", "evidence_research"):
            return self.max_steps_research
        return self.max_steps_qa

    @classmethod
    def from_env(cls) -> "RuntimeSettings":
        kind = _env("TOXAGENT_RUNTIME_KIND", cls.kind)
        if kind not in RUNTIME_KINDS:
            # A leftover `opencode` must stop the start-up: falling back to
            # `none` would quietly turn an agent stack into a predictor.
            raise ValueError(
                f"TOXAGENT_RUNTIME_KIND={kind!r} is not one of {RUNTIME_KINDS}"
            )
        return cls(
            kind=kind,
            provider_id=_env("TOXAGENT_PROVIDER_ID", cls.provider_id),
            model_id=_env("TOXAGENT_MODEL_ID", cls.model_id),
            llm_api_key=_env("TOXAGENT_LLM_API_KEY"),
            llm_base_url=_env("TOXAGENT_LLM_BASE_URL").rstrip("/"),
            llm_allowed_models=_list("TOXAGENT_LLM_ALLOWED_MODELS", ()),
            turn_deadline_s=_int(
                "TOXAGENT_TURN_DEADLINE_S",
                run_budget_preset()[1].get("turn_deadline_s", cls.turn_deadline_s),
            ),
            report_turn_deadline_s=_int(
                "TOXAGENT_REPORT_TURN_DEADLINE_S", cls.report_turn_deadline_s
            ),
            max_steps_qa=_int("TOXAGENT_MAX_STEPS_QA", cls.max_steps_qa),
            max_steps_research=_int("TOXAGENT_MAX_STEPS_RESEARCH", cls.max_steps_research),
            max_steps_report=_int("TOXAGENT_MAX_STEPS_REPORT", cls.max_steps_report),
            max_tokens_per_turn=_int(
                "TOXAGENT_MAX_TOKENS_PER_TURN", cls.max_tokens_per_turn
            ),
        )


@dataclass(frozen=True)
class SpendSettings:
    """Daily caps on agent runs and model tokens (``application/runs/spend.py``).

    Days are UTC. 0 means no limit, which only a benchmark or a single-user
    machine should choose: with open sign-up every account spends the
    operator's key.
    """

    daily_runs_per_user: int = 100
    daily_tokens_per_user: int = 3_000_000
    daily_runs_workspace: int = 1_000
    daily_tokens_workspace: int = 20_000_000

    @classmethod
    def from_env(cls) -> "SpendSettings":
        settings = cls(
            daily_runs_per_user=_int(
                "TOXAGENT_DAILY_RUNS_PER_USER", cls.daily_runs_per_user
            ),
            daily_tokens_per_user=_int(
                "TOXAGENT_DAILY_TOKENS_PER_USER", cls.daily_tokens_per_user
            ),
            daily_runs_workspace=_int(
                "TOXAGENT_DAILY_RUNS_WORKSPACE", cls.daily_runs_workspace
            ),
            daily_tokens_workspace=_int(
                "TOXAGENT_DAILY_TOKENS_WORKSPACE", cls.daily_tokens_workspace
            ),
        )
        if min(settings.daily_runs_per_user, settings.daily_tokens_per_user,
               settings.daily_runs_workspace, settings.daily_tokens_workspace) < 0:
            raise ValueError("daily spend caps must be 0 (no limit) or positive")
        return settings


@dataclass(frozen=True)
class ResearchSettings:
    provider: str = "europepmc"
    base_url: str = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    #: Only these hosts may be reached for evidence. A model cannot add one.
    allowed_hosts: tuple[str, ...] = ("www.ebi.ac.uk", "europepmc.org")
    timeout_s: float = 20.0
    hard_timeout_s: float = 45.0
    max_results: int = 10
    contact_email: str = ""
    #: remaining-plan W3-06 ("provider circuit breaker/backoff"): after this
    #: many consecutive failed requests, the provider stops being called at
    #: all for `circuit_reset_after_s` and every call fails fast with
    #: EvidenceUnavailable instead of paying a full timeout each time. See
    #: research/circuit_breaker.py.
    circuit_failure_threshold: int = 5
    circuit_reset_after_s: float = 30.0
    #: The largest response body this client will read. A timeout bounds how
    #: long a remote host may take; nothing bounded how much it could send,
    #: and `response.json()` reads the whole body into memory first. A
    #: multi-tenant deployment cannot let a third party decide how much of its
    #: memory to use. EuropePMC's own pages at `max_results` are tens of
    #: kilobytes, so this is orders of magnitude of headroom.
    max_response_bytes: int = 8 * 1024 * 1024
    #: Content types that may be parsed. `accept: application/json` is a
    #: request header — a wish, not a constraint on what comes back.
    allowed_content_types: tuple[str, ...] = ("application/json", "text/json")
    #: Full text comes back as JATS XML, so it gets its own allowlist rather
    #: than widening the JSON one every search response is checked against.
    allowed_full_text_content_types: tuple[str, ...] = ("application/xml", "text/xml")
    #: provider=snapshot only: an eval-fixture-v1 file whose ``evidence``
    #: section is served instead of a network provider, and an optional
    #: injected fault (research/providers/snapshot.py). Benchmarks only.
    snapshot_path: str = ""
    snapshot_fault: str = ""
    #: provider=corpus only (W7-04): a ``research-corpus-v1`` JSONL ranked with
    #: BM25 instead of a network provider, pinned by hash because a benchmark
    #: corpus is licensed material that does not live in this repository
    #: (research/providers/corpus.py). Benchmarks only.
    corpus_path: str = ""
    corpus_sha256: str = ""
    #: provider=snapshot|corpus only (#43): a ``frozen-full-text-v1`` store,
    #: pinned by hash, from which read_evidence_text is served offline. Without
    #: one a frozen deployment has no text tool. Benchmarks only.
    full_text_path: str = ""
    full_text_sha256: str = ""
    #: The controlled web lane (M2 pilot, research/providers/web_search.py). Off
    #: unless a key is set; it reaches only the named domains. Never in logs.
    #: The source-status check (M3, research/providers/crossref_status.py): asks Crossref which
    #: notices name a DOI. Another outward channel, so off until a person turns it on.
    status_check_enabled: bool = False
    status_check_url: str = "https://api.crossref.org"
    web_api_key: str = ""
    web_url: str = "https://api.tavily.com"
    web_domains: tuple[str, ...] = (
        "ncbi.nlm.nih.gov", "europepmc.org", "epa.gov", "fda.gov", "oecd.org",
        "efsa.europa.eu", "ema.europa.eu", "pubchem.ncbi.nlm.nih.gov", "comptox.epa.gov",
        "tox21.gov", "ntp.niehs.nih.gov",
    )
    #: A SearXNG instance the deployment runs (research/providers/searxng.py). Off unless set. It is
    #: the free web lane; Tavily, when it has a key, answers if SearXNG cannot.
    searxng_url: str = ""

    @classmethod
    def from_env(cls) -> "ResearchSettings":
        return cls(
            provider=_env("TOXAGENT_RESEARCH_PROVIDER", cls.provider),
            base_url=_env("TOXAGENT_RESEARCH_URL", cls.base_url).rstrip("/"),
            allowed_hosts=_list("TOXAGENT_RESEARCH_ALLOWED_HOSTS", cls.allowed_hosts),
            timeout_s=_float("TOXAGENT_RESEARCH_TIMEOUT", cls.timeout_s),
            hard_timeout_s=_float("TOXAGENT_RESEARCH_HARD_TIMEOUT", cls.hard_timeout_s),
            max_results=_int("TOXAGENT_RESEARCH_MAX_RESULTS", cls.max_results),
            contact_email=_env("TOXAGENT_RESEARCH_CONTACT"),
            circuit_failure_threshold=_int(
                "TOXAGENT_RESEARCH_CIRCUIT_FAILURE_THRESHOLD", cls.circuit_failure_threshold
            ),
            max_response_bytes=_int(
                "TOXAGENT_RESEARCH_MAX_RESPONSE_BYTES", cls.max_response_bytes
            ),
            circuit_reset_after_s=_float(
                "TOXAGENT_RESEARCH_CIRCUIT_RESET_AFTER_S", cls.circuit_reset_after_s
            ),
            snapshot_path=_env("TOXAGENT_RESEARCH_SNAPSHOT_PATH"),
            snapshot_fault=_env("TOXAGENT_RESEARCH_SNAPSHOT_FAULT"),
            corpus_path=_env("TOXAGENT_RESEARCH_CORPUS_PATH"),
            corpus_sha256=_env("TOXAGENT_RESEARCH_CORPUS_SHA256"),
            full_text_path=_env("TOXAGENT_RESEARCH_FULL_TEXT_PATH"),
            full_text_sha256=_env("TOXAGENT_RESEARCH_FULL_TEXT_SHA256"),
            status_check_enabled=_env("TOXAGENT_SOURCE_STATUS_ENABLED").lower() in ("1", "true", "yes"),
            status_check_url=_env("TOXAGENT_SOURCE_STATUS_URL", cls.status_check_url),
            web_api_key=_env("TOXAGENT_WEB_SEARCH_API_KEY"),
            web_url=_env("TOXAGENT_WEB_SEARCH_URL", cls.web_url),
            web_domains=_list("TOXAGENT_WEB_ALLOWED_DOMAINS", cls.web_domains),
            searxng_url=_env("TOXAGENT_SEARXNG_URL").rstrip("/"),
        )


@dataclass(frozen=True)
class ActivitySettings:
    """Activity screenings replayed from frozen records (#44, flag
    activity_replay_v1).

    No activity model is served by this deployment: a screening reaches a
    session only from this pinned file of ``frozen-screening-v1`` records, so a
    recorded run can be tied to the exact artifacts it read. Empty ``replay_path``
    means no screening can be attached.
    """

    replay_path: str = ""
    replay_sha256: str = ""

    @classmethod
    def from_env(cls) -> "ActivitySettings":
        return cls(
            replay_path=_env("TOXAGENT_ACTIVITY_REPLAY_PATH"),
            replay_sha256=_env("TOXAGENT_ACTIVITY_REPLAY_SHA256"),
        )


@dataclass(frozen=True)
class CompoundSettings:
    """The compound-information provider (report spec section 9).

    Pluggable exactly like ``ResearchSettings``: an empty ``provider`` means no
    substance provider is configured here, ``resolve_compound_record`` is never
    registered, and a report records an identity gap instead of calling a tool
    that could only fail. The transport limits are duplicated rather than
    shared because the two providers are separately rate-limited by separate
    organisations, and one tightening its budget must not silently change the
    other's.
    """

    provider: str = "pubchem"
    base_url: str = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    #: Only these hosts may be reached for compound identity. A model cannot
    #: add one; provider selection is server policy (spec section 9).
    allowed_hosts: tuple[str, ...] = ("pubchem.ncbi.nlm.nih.gov",)
    timeout_s: float = 10.0
    hard_timeout_s: float = 30.0
    circuit_failure_threshold: int = 5
    circuit_reset_after_s: float = 30.0
    max_response_bytes: int = 2 * 1024 * 1024
    allowed_content_types: tuple[str, ...] = ("application/json", "text/json")
    #: Total attempts for a *transport* failure or a 5xx — connect refused,
    #: read timeout, provider having a bad minute. Never for a 404, a 429 or a
    #: malformed payload: those are answers, and asking again returns the same
    #: one at twice the cost. Two retries sit comfortably inside a run
    #: deadline; more would spend a user's turn waiting.
    retry_attempts: int = 3
    retry_backoff_s: float = 0.25

    @classmethod
    def from_env(cls) -> "CompoundSettings":
        return cls(
            provider=_env("TOXAGENT_COMPOUND_PROVIDER", cls.provider),
            base_url=_env("TOXAGENT_COMPOUND_URL", cls.base_url).rstrip("/"),
            allowed_hosts=_list("TOXAGENT_COMPOUND_ALLOWED_HOSTS", cls.allowed_hosts),
            timeout_s=_float("TOXAGENT_COMPOUND_TIMEOUT", cls.timeout_s),
            hard_timeout_s=_float("TOXAGENT_COMPOUND_HARD_TIMEOUT", cls.hard_timeout_s),
            circuit_failure_threshold=_int(
                "TOXAGENT_COMPOUND_CIRCUIT_FAILURE_THRESHOLD", cls.circuit_failure_threshold
            ),
            circuit_reset_after_s=_float(
                "TOXAGENT_COMPOUND_CIRCUIT_RESET_AFTER_S", cls.circuit_reset_after_s
            ),
            max_response_bytes=_int(
                "TOXAGENT_COMPOUND_MAX_RESPONSE_BYTES", cls.max_response_bytes
            ),
            retry_attempts=_int("TOXAGENT_COMPOUND_RETRY_ATTEMPTS", cls.retry_attempts),
            retry_backoff_s=_float(
                "TOXAGENT_COMPOUND_RETRY_BACKOFF_S", cls.retry_backoff_s
            ),
        )


@dataclass(frozen=True)
class IndependentEvidenceSettings:
    """The sources for the evidence ladder (docs/agent-layer/evidence-standing.md).

    ChEMBL answers rungs one and three (measured values, of this molecule and of
    its neighbours); openFDA answers rung two (label and complete-response-letter
    passages about the molecule). Both are public, unauthenticated services, so
    like PubChem they are on whenever the deployment can reach them and off when
    ``TOXAGENT_INDEPENDENT_EVIDENCE`` is ``off``. Neither host can be named by a
    model: provider selection is server policy.

    ChEMBL's web service is slow and erratic (observed 2026-12-24: a lookup by
    InChIKey took 28 s, an activity query 35 s, a similarity search 1 s, and one
    filtered molecule query answered 500), so its budget is generous and a
    failure is reported as ``unavailable``, never as empty.
    """

    enabled: bool = True
    chembl_url: str = "https://www.ebi.ac.uk/chembl/api/data"
    openfda_url: str = "https://api.fda.gov"
    allowed_hosts: tuple[str, ...] = ("www.ebi.ac.uk", "api.fda.gov")
    timeout_s: float = 10.0
    hard_timeout_s: float = 45.0
    circuit_failure_threshold: int = 3
    circuit_reset_after_s: float = 60.0
    max_response_bytes: int = 8 * 1024 * 1024
    allowed_content_types: tuple[str, ...] = ("application/json", "text/json")
    retry_attempts: int = 2
    retry_backoff_s: float = 0.5
    #: Rung three's neighbourhood. A policy choice, not a finding: recorded on
    #: every result that used it, and changing it is a reviewed change.
    similarity_floor_percent: int = 70
    max_neighbours: int = 8

    @classmethod
    def from_env(cls) -> "IndependentEvidenceSettings":
        return cls(
            enabled=_env("TOXAGENT_INDEPENDENT_EVIDENCE", "on").strip().lower() not in
            ("off", "0", "false", "no", ""),
            chembl_url=_env("TOXAGENT_CHEMBL_URL", cls.chembl_url).rstrip("/"),
            openfda_url=_env("TOXAGENT_OPENFDA_URL", cls.openfda_url).rstrip("/"),
            allowed_hosts=_list("TOXAGENT_INDEPENDENT_EVIDENCE_HOSTS", cls.allowed_hosts),
            timeout_s=_float("TOXAGENT_INDEPENDENT_EVIDENCE_TIMEOUT", cls.timeout_s),
            hard_timeout_s=_float("TOXAGENT_INDEPENDENT_EVIDENCE_HARD_TIMEOUT", cls.hard_timeout_s),
            similarity_floor_percent=_int(
                "TOXAGENT_INDEPENDENT_EVIDENCE_SIMILARITY", cls.similarity_floor_percent),
            max_neighbours=_int("TOXAGENT_INDEPENDENT_EVIDENCE_NEIGHBOURS", cls.max_neighbours),
        )


@dataclass(frozen=True)
class OcrSettings:
    """Optical structure recognition (image -> SMILES). Pluggable like
    ``ResearchSettings``: an empty ``base_url`` means no OCR service is
    configured for this deployment, and ``api/app.py`` never builds a client
    for it — the same shape as an unconfigured research provider, not a
    special case."""

    base_url: str = ""
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 60.0

    @classmethod
    def from_env(cls) -> "OcrSettings":
        return cls(
            base_url=_env("TOXAGENT_OCR_URL", cls.base_url).rstrip("/"),
            connect_timeout_s=_float("TOXAGENT_OCR_CONNECT_TIMEOUT", cls.connect_timeout_s),
            read_timeout_s=_float("TOXAGENT_OCR_READ_TIMEOUT", cls.read_timeout_s),
        )


@dataclass(frozen=True)
class SecuritySettings:
    """Who may call the product API.

    ``static_tokens`` exists so the stack runs end to end without an identity
    provider; it is refused when ``environment`` is ``production``.
    """

    environment: str = "development"
    static_tokens: tuple[str, ...] = ()
    #: Browser origins allowed to call the product API. Empty means no
    #: CORS middleware is mounted at all — a production deployment that
    #: forgets to set this fails closed (no browser client works) rather
    #: than open (every origin works).
    cors_allow_origins: tuple[str, ...] = ()
    #: The identity provider that issues product user tokens.
    #:
    #: Set these three and the control plane verifies asymmetric tokens
    #: against the provider's published keys, with issuer and audience
    #: required. Production accepts nothing else.
    oidc_issuer: str = ""
    oidc_audience: str = ""
    oidc_jwks_url: str = ""
    #: How long a fetched key set is reused. Short enough that a rotated key
    #: is picked up without a restart, long enough that the provider is not
    #: called per request. A `kid` that is not in the cache forces a refetch
    #: regardless, which is what makes rotation work mid-TTL.
    oidc_jwks_cache_s: int = 300
    #: Claim holding the user's roles.
    oidc_roles_claim: str = "roles"

    @property
    def oidc_configured(self) -> bool:
        return bool(self.oidc_issuer and self.oidc_audience and self.oidc_jwks_url)

    @classmethod
    def from_env(cls) -> "SecuritySettings":
        settings = cls(
            environment=_env("TOXAGENT_ENV", cls.environment),
            static_tokens=_list("TOXAGENT_STATIC_TOKENS", cls.static_tokens),
            cors_allow_origins=_list("TOXAGENT_CORS_ALLOW_ORIGINS", cls.cors_allow_origins),
            oidc_issuer=_env("TOXAGENT_OIDC_ISSUER").rstrip("/"),
            oidc_audience=_env("TOXAGENT_OIDC_AUDIENCE"),
            oidc_jwks_url=_env("TOXAGENT_OIDC_JWKS_URL"),
            oidc_jwks_cache_s=_int("TOXAGENT_OIDC_JWKS_CACHE_S", cls.oidc_jwks_cache_s),
            oidc_roles_claim=_env("TOXAGENT_OIDC_ROLES_CLAIM", cls.oidc_roles_claim),
        )
        partial = [
            name for name, value in (
                ("TOXAGENT_OIDC_ISSUER", settings.oidc_issuer),
                ("TOXAGENT_OIDC_AUDIENCE", settings.oidc_audience),
                ("TOXAGENT_OIDC_JWKS_URL", settings.oidc_jwks_url),
            ) if not value
        ]
        if partial and len(partial) < 3:
            # Half-configured is the dangerous state: without an audience the
            # verifier accepts a token minted for a different service by the
            # same provider, and without an issuer it accepts one from any
            # provider at all.
            raise ValueError(
                "OIDC needs issuer, audience and JWKS URL together; missing "
                + ", ".join(partial)
            )
        if settings.oidc_configured and not settings.oidc_jwks_url.startswith("https://"):
            raise ValueError("TOXAGENT_OIDC_JWKS_URL must be https")
        if settings.environment == "production":
            if settings.static_tokens:
                raise ValueError(
                    "TOXAGENT_STATIC_TOKENS is a development shim and must be empty in production"
                )
            if not settings.oidc_configured:
                raise ValueError(
                    "production needs an identity provider: set TOXAGENT_OIDC_ISSUER, "
                    "TOXAGENT_OIDC_AUDIENCE and TOXAGENT_OIDC_JWKS_URL"
                )
        return settings


@dataclass(frozen=True)
class WorkerSettings:
    """How this process hands its runs on when it stops.

    Every process executes the runs it accepts. A run is leased to the process that holds it
    (``application/runs/scheduler.py``); if that process dies, or drains at shutdown, another
    replica adopts the run from its stored envelope.
    """

    #: On shutdown, how long in-flight runs get to finish before they are
    #: handed to another replica. A handed-off run is not cancelled.
    drain_grace_s: float = 20.0
    #: Executions a run may have: the first, plus adoptions after a replica died
    #: or drained. Two means one recovery generation.
    max_run_attempts: int = 2

    @classmethod
    def from_env(cls) -> "WorkerSettings":
        settings = cls(
            drain_grace_s=_float("TOXAGENT_DRAIN_GRACE_S", cls.drain_grace_s),
            max_run_attempts=_int("TOXAGENT_MAX_RUN_ATTEMPTS", cls.max_run_attempts),
        )
        if settings.max_run_attempts < 1 or settings.drain_grace_s < 0:
            raise ValueError("drain grace must not be negative and run attempts must be positive")
        return settings


@dataclass(frozen=True)
class Settings:
    database_url: str
    predictor: PredictorSettings
    policy: PolicySettings
    predict: PredictSettings
    runtime: RuntimeSettings
    research: ResearchSettings
    compound: CompoundSettings
    ocr: OcrSettings
    security: SecuritySettings
    independent_evidence: "IndependentEvidenceSettings" = field(
        default_factory=lambda: IndependentEvidenceSettings())
    profiles_dir: Path = PACKAGE_ROOT / "agent_profiles"
    #: remaining-plan W4-07: where a FilesystemObjectStore (the only
    #: implementation this deployment has today — see
    #: persistence/object_store.py's module docstring on why there is no GCS
    #: adapter yet) persists uploaded attachment bytes when no object_store
    #: is injected explicitly (tests always inject one; api/app.py's real
    #: default construction is what reads this).
    object_store_dir: Path = SERVICE_ROOT / ".data" / "attachments"
    #: Root log level. The handler and its JSON format are installed by
    #: `observability.configure_logging`; before that there was no logging
    #: configuration at all and records took whatever uvicorn's default did
    #: with them.
    log_level: str = "INFO"
    database: "DatabaseSettings" = field(default_factory=lambda: DatabaseSettings())
    worker: WorkerSettings = field(default_factory=WorkerSettings)
    activity: ActivitySettings = field(default_factory=ActivitySettings)
    spend: SpendSettings = field(default_factory=SpendSettings)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=_env("TOXAGENT_DATABASE_URL", "sqlite+aiosqlite:///./toxagent.db"),
            predictor=PredictorSettings.from_env(),
            policy=PolicySettings.from_env(),
            predict=PredictSettings.from_env(),
            runtime=RuntimeSettings.from_env(),
            research=ResearchSettings.from_env(),
            compound=CompoundSettings.from_env(),
            ocr=OcrSettings.from_env(),
            security=SecuritySettings.from_env(),
            independent_evidence=IndependentEvidenceSettings.from_env(),
            profiles_dir=Path(_env("TOXAGENT_PROFILES_DIR") or PACKAGE_ROOT / "agent_profiles"),
            object_store_dir=Path(
                _env("TOXAGENT_OBJECT_STORE_DIR") or SERVICE_ROOT / ".data" / "attachments"
            ),
            log_level=_env("TOXAGENT_LOG_LEVEL", cls.log_level),
            database=DatabaseSettings.from_env(),
            worker=WorkerSettings.from_env(),
            activity=ActivitySettings.from_env(),
            spend=SpendSettings.from_env(),
        )


@dataclass(frozen=True)
class DatabaseSettings:
    """Bounded pool and statement settings for production PostgreSQL.

    SQLite ignores pool sizing; keeping the values here still makes one
    deployment's connection budget explicit and testable.
    """
    pool_size: int = 8
    max_overflow: int = 8
    pool_timeout_s: float = 30.0
    pool_recycle_s: int = 1800
    command_timeout_s: float = 60.0
    statement_timeout_ms: int = 60_000
    lock_timeout_ms: int = 5_000
    echo: bool = False

    @classmethod
    def from_env(cls) -> "DatabaseSettings":
        settings = cls(
            pool_size=_int("TOXAGENT_DB_POOL_SIZE", cls.pool_size),
            max_overflow=_int("TOXAGENT_DB_MAX_OVERFLOW", cls.max_overflow),
            pool_timeout_s=_float("TOXAGENT_DB_POOL_TIMEOUT_S", cls.pool_timeout_s),
            pool_recycle_s=_int("TOXAGENT_DB_POOL_RECYCLE_S", cls.pool_recycle_s),
            command_timeout_s=_float("TOXAGENT_DB_COMMAND_TIMEOUT_S", cls.command_timeout_s),
            statement_timeout_ms=_int("TOXAGENT_DB_STATEMENT_TIMEOUT_MS", cls.statement_timeout_ms),
            lock_timeout_ms=_int("TOXAGENT_DB_LOCK_TIMEOUT_MS", cls.lock_timeout_ms),
            echo=_bool("TOXAGENT_DB_ECHO", cls.echo),
        )
        if settings.pool_size < 1 or settings.max_overflow < 0 or settings.pool_timeout_s <= 0:
            raise ValueError("database pool settings must be positive (max overflow may be zero)")
        return settings
