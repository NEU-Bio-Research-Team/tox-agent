"""One run, as a flow of stages: pure, from rows already loaded.

``build_flow`` takes the rows of a run (see ``store.load_run``) and returns the
nodes and edges a viewer draws. Nothing here touches a database, so the same
function serves the live viewer and the tests, and a row the product has not
written yet cannot be drawn by accident.

A node is a stage the system went through, not a span: admission, route, the
model turn, the hard validator, the reviewer, the release gate, the answer. A
model turn carries the tool calls it made as children. What the product did not
keep (the system prompt, the tool results beyond the model's view) is not
drawn: a section says "not stored" rather than leaving a gap.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

PREVIEW = 1500          # characters of a text preview in a node
JSON_PREVIEW = 3000     # characters of a JSON preview in a node
SMALL = 240

PHASE_TITLE = {
    "investigator": "Investigator",
    "review_initial": "Reviewer",
    "review_final": "Reviewer (after repair)",
    "semantic_repair": "Repair",
    "hard_correction": "Hard correction",
}

#: Which entry of the release's ``reviews`` each reviewer turn recorded: the
#: first review judges the candidate, the second the repaired answer.
REVIEW_ROUND_OF_PHASE = {"review_initial": 0, "review_final": 1}


# -- small helpers ----------------------------------------------------------

def _dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def _iso(value: Any) -> str | None:
    d = _dt(value)
    return d.isoformat() if d else None


def _ms(start: Any, end: Any) -> int | None:
    a, b = _dt(start), _dt(end)
    return round((b - a).total_seconds() * 1000) if a and b else None


def _obj(value: Any) -> Any:
    """A JSON column that may arrive as text (SQLite) or already decoded."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _cut(text: Any, limit: int = PREVIEW) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + f"… [{len(text) - limit} more characters]"


def _pretty(value: Any, limit: int = JSON_PREVIEW) -> str:
    try:
        return _cut(json.dumps(value, indent=2, ensure_ascii=False, default=str), limit)
    except (TypeError, ValueError):
        return _cut(value, limit)


#: Which tab of a node's panel a section belongs to: what went in, what came out,
#: and facts about the step (the same split a workflow editor shows per node).
_INPUT = ("Text", "Part ", "Arguments", "System prompt", "Prompt budget", "Subject binding",
          "Effective budget", "Predictor bindings", "Contract", "Draft text")
_OUTPUT = ("Decision", "Reason codes", "Raw decision", "Result the model saw", "Answer text", "Error",
           "Reasoning", "Verdicts", "Review result", "Candidate", "Violations", "Answer draft", "Claims",
           "Limitations", "Detail", "Claim review state", "What a model would be shown", "Provenance")


def _tab(title: str) -> str:
    if title.startswith(_INPUT):
        return "input"
    if title.startswith(_OUTPUT):
        return "output"
    return "meta"


def kv(title: str, **pairs: Any) -> dict:
    return {"title": title, "type": "kv",
            "items": [[k.replace("_", " "), "" if v is None else str(v)] for k, v in pairs.items()]}


def text(title: str, body: Any, limit: int = PREVIEW) -> dict:
    return {"title": title, "type": "text", "body": _cut(body, limit)}


def code(title: str, value: Any, limit: int = JSON_PREVIEW) -> dict:
    return {"title": title, "type": "json", "body": _pretty(value, limit)}


def chips(title: str, values: list[str]) -> dict:
    return {"title": title, "type": "chips", "items": [str(v) for v in values]}


def _node(node_id: str, kind: str, title: str, subtitle: str = "", status: str = "neutral",
          at: Any = None, ms: int | None = None, sections: list[dict] | None = None) -> dict:
    sections = sections or []
    for section in sections:
        section["tab"] = _tab(section["title"])
    return {"id": node_id, "kind": kind, "title": title, "subtitle": subtitle, "status": status,
            "at": _iso(at), "ms": ms, "tokens": None, "sections": sections}


# -- the builder -------------------------------------------------------------

def _ladder_section(projection: Any) -> dict | None:
    """The evidence ladder's result at a glance (``assess_prediction_standing``).

    The raw projection is several thousand characters and is cut; the verdict, the mode
    and the state of every rung and source are what a reader of a run looks for first.
    ``None`` for any other observation."""
    if not isinstance(projection, dict) or projection.get("schema_version") != "evidence-standing-v1":
        return None
    rungs = {name: body.get("state") for name, body in (projection.get("rungs") or {}).items()}
    lookups = {name: body.get("state") for name, body in (projection.get("lookups") or {}).items()}
    section = kv(
        "Evidence ladder", verdict=projection.get("verdict"), mode=projection.get("mode"),
        why_undetermined=projection.get("why_undetermined"),
        independent_origins=projection.get("independent_origins"),
        rungs=json.dumps(rungs), sources=json.dumps(lookups),
        claim_recipes=len((projection.get("claim_recipes") or {}).get("claims") or ()),
        refused_transcriptions=len(projection.get("refused_transcriptions") or ()),
        missing="; ".join(projection.get("missing") or ()) or None)
    return section


def build_flow(data: dict[str, Any]) -> dict[str, Any]:
    run = data["run"]
    events = sorted(data.get("events", []), key=lambda e: e["sequence"])
    tools = sorted(data.get("tool_calls", []), key=lambda t: _dt(t["started_at"]) or _dt(run["created_at"]))
    usage = sorted(data.get("usage", []), key=lambda u: _dt(u["reported_at"]))
    drafts = sorted(data.get("drafts", []), key=lambda d: d["generation"])
    release = data.get("release")
    answer = data.get("answer")
    state = _obj((data.get("decision_state") or {}).get("state")) or {}
    snapshot = data.get("snapshot") or {}
    observations = data.get("observations", {})
    bindings = data.get("bindings", {})

    tool_events: dict[str, dict[str, dict]] = {}
    for e in events:
        if e["entity_type"] == "tool_call" and e["type"].startswith("tool."):
            tool_events.setdefault(e["entity_id"], {})[e["type"]] = _obj(e["payload"]) or {}

    pre: list[dict] = []
    timeline: list[tuple[datetime, int, dict, list[dict]]] = []
    post: list[dict] = []

    # 1. the question
    message = data.get("message")
    if message:
        parts = message.get("parts", [])
        question = " ".join(
            str((_obj(p["content"]) or {}).get("text", "")) for p in parts if p["type"] == "text"
        ).strip()
        other = [p for p in parts if p["type"] != "text"]
        label = question or ", ".join(
            f"{p['type']}: {(_obj(p['content']) or {}).get('smiles', '') if isinstance(_obj(p['content']), dict) else ''}".rstrip(": ")
            for p in other) or "(no text)"
        pre.append(_node("message", "message", "Question", _cut(label, 70),
                         at=message["created_at"],
                         sections=[text("Text", question or "(no text part)")]
                         + [code(f"Part {p['index']} ({p['type']})", _obj(p["content"]))
                            for p in parts if p["type"] != "text"]))

    # 2. the route
    decision = _obj(snapshot.get("intent_decision"))
    if isinstance(decision, dict):
        pre.append(_node(
            "route", "route", "Route", f"{decision.get('intent', '?')} · {decision.get('confidence', '?')}",
            at=snapshot.get("created_at"),
            sections=[kv("Decision", intent=decision.get("intent"), confidence=decision.get("confidence"),
                         router_version=decision.get("router_version"),
                         requested_hint=decision.get("requested_hint"),
                         hint_honoured=decision.get("hint_honoured")),
                      chips("Reason codes", decision.get("reason_codes") or []),
                      code("Raw decision", decision)]))

    # 3. what the run was asked to do
    contract = state.get("goal_contract")
    if contract:
        route = contract.get("route") if isinstance(contract, dict) else None
        pre.append(_node("contract", "contract", "Goal contract", f"route: {route}" if route else "",
                         at=snapshot.get("created_at"), sections=[code("Contract", contract, 6000)]))

    # 4. admission
    budget = _obj(snapshot.get("effective_budget"))
    subject = _obj(snapshot.get("subject_binding"))
    pre.append(_node(
        "admission", "admission", "Admission",
        f"{run['lane']} · {snapshot.get('ai_model_id') or 'default model'}", at=run["created_at"],
        sections=[kv("Run", run_id=run["id"], intent=run["intent"], lane=run["lane"],
                     created=_iso(run["created_at"]), deadline=_iso(run["deadline_at"]),
                     model_choice=snapshot.get("ai_model_id") or "(default)"),
                  *( [code("Subject binding", subject)] if subject else [] ),
                  *( [code("Effective budget", budget)] if budget else [] ),
                  *( [code("Predictor bindings", _obj(snapshot.get("predictor_bindings")))]
                     if snapshot.get("predictor_bindings") else [] )]))

    # 5. model turns, each with its tool calls
    turns = [e for e in events if e["type"] == "agent.trace" and (_obj(e["payload"]) or {}).get("kind") == "turn"]
    end_of_run = _dt(run["ended_at"]) or _dt(run["created_at"])
    windows: list[tuple[datetime, datetime, dict, dict]] = []
    for i, e in enumerate(turns):
        payload = _obj(e["payload"]) or {}
        start = _dt(e["occurred_at"])
        stop = _dt(turns[i + 1]["occurred_at"]) if i + 1 < len(turns) else end_of_run + timedelta(seconds=1)
        windows.append((start, stop, payload, e))

    def in_window(when: Any, lo: datetime, hi: datetime) -> bool:
        w = _dt(when)
        return w is not None and lo <= w < hi

    review_counts = []
    if release:
        detail = _obj(release.get("detail"))
        review_counts = (detail or {}).get("reviews", []) if isinstance(detail, dict) else []

    drafts_by_call: dict[str, dict] = {}
    submits = [t for t in tools if t["tool_name"] in ("submit_grounded_answer", "submit_answer_repair")]
    for d in drafts:
        created = _dt(d["created_at"])
        for t in submits:
            lo, hi = _dt(t["started_at"]), _dt(t["ended_at"])
            if lo and hi and created and (lo.timestamp() - 1) <= created.timestamp() <= (hi.timestamp() + 1):
                drafts_by_call[t["id"]] = d
                break

    review_turns_seen = 0
    for index, (start, stop, payload, _event) in enumerate(windows):
        phase = payload.get("phase") or "turn"
        mine = [t for t in tools if in_window(t["started_at"], start, stop)]
        used = [u for u in usage if in_window(u["reported_at"], start, stop)]
        reasoning: dict[str, dict] = {}
        for e in events:
            if e["type"] == "agent.reasoning" and in_window(e["occurred_at"], start, stop):
                p = _obj(e["payload"]) or {}
                reasoning[p.get("part_id", "?")] = p
        tot_t = sum(u.get("total_tokens") or ((u["input_tokens"] or 0) + (u["output_tokens"] or 0)) for u in used)
        in_t = sum(u["input_tokens"] or 0 for u in used)
        out_t = sum(u["output_tokens"] or 0 for u in used)
        think_t = sum(u["reasoning_tokens"] or 0 for u in used)
        cache_t = sum(u["cache_read_tokens"] or 0 for u in used)
        cost = sum(float(u["cost_amount"] or 0) for u in used)
        failed = [t for t in mine if t["status"] == "error"]
        last = max([_dt(t["ended_at"]) for t in mine if t["ended_at"]] + [_dt(u["reported_at"]) for u in used]
                   + [start])
        manifest = {}
        for u in used[:1]:
            b = bindings.get(u["runtime_binding_id"])
            if b:
                manifest = _obj(b.get("runtime_manifest")) or {}
        sections = [
            kv("Turn", phase=phase, profile=payload.get("profile"), model=payload.get("model_id"),
               provider=payload.get("provider_id"), auth_mode=payload.get("auth_mode"),
               tools_offered=payload.get("tool_count"), prompt_tokens=payload.get("prompt_tokens"),
               step_cap=manifest.get("step_cap")),
            kv("Usage", model_calls=len(used), total_tokens=tot_t, fresh_input_tokens=in_t, output_tokens=out_t,
               reasoning_tokens=think_t, cache_read_tokens=cache_t, cost_usd=f"{cost:.6f}"),
        ]
        if manifest.get("prompt_budget"):
            sections.append(code("Prompt budget", manifest["prompt_budget"]))
        sections.append(text("System prompt", "not stored (only its hash is kept on the run)"))
        if reasoning:
            sections.append({"title": "Reasoning (as streamed, unverified)", "type": "text",
                             "body": _cut("\n\n".join(str(p.get("text", "")) for p in reasoning.values()), 2400)})
        if phase.startswith("review"):
            # One round per reviewer turn. Every round used to be drawn in every
            # reviewer node, so the first review looked as if it had also
            # judged the repaired answer, and the second as if it had judged
            # the original.
            round_index = REVIEW_ROUND_OF_PHASE.get(phase, review_turns_seen)
            review_turns_seen += 1
            r = review_counts[round_index] if round_index < len(review_counts) else None
            if r:
                scoped = r.get("scoped") or {}
                sections.append(kv(
                    "Review result", status=r.get("status"), counts=json.dumps(r.get("counts")),
                    # After a claim-scoped repair only the changed claims go back to the reviewer;
                    # the rest keep the verdict of the first round, and say so.
                    **({"judged_again": scoped.get("judged_again"),
                        "kept_from_first_review": scoped.get("carried")} if scoped else {})))
                sections.append({"title": "Verdicts", "type": "list", "items": [
                    f"{v.get('verdict')}: {_cut(v.get('reason'), 400)}" for v in r.get("verdicts", [])]})
        status = "error" if mine and len(failed) == len(mine) else ("warn" if failed else "ok")
        node = _node(f"turn-{index}", "turn", PHASE_TITLE.get(phase, phase.replace("_", " ").title()),
                     f"{payload.get('model_id', '?')} · {len(used)} model calls · {len(mine)} tool calls",
                     status=status, at=start, ms=_ms(start, last), sections=sections)
        node["tokens"] = tot_t
        children = []
        for n, t in enumerate(mine):
            ev = tool_events.get(t["id"], {})
            started, failed_ev = ev.get("tool.started", {}), ev.get("tool.failed", {})
            obs_ids = _obj(t["observation_ids"]) or []
            tool_sections = [kv("Call", tool=t["tool_name"], phase=t["phase"], status=t["status"],
                                error_code=t["error_code"], duration_ms=t["duration_ms"],
                                started=_iso(t["started_at"]))]
            if started.get("arguments_preview"):
                tool_sections.append(text("Arguments (preview)", started["arguments_preview"]))
            else:
                tool_sections.append(text("Arguments", "none recorded"))
            if failed_ev.get("message"):
                tool_sections.append(text("Error", f"{failed_ev.get('error_code')}: {failed_ev['message']}"))
            for oid in obs_ids[:4]:
                o = observations.get(oid)
                if o:
                    projection = _obj(o.get("model_projection"))
                    ladder = _ladder_section(projection)
                    if ladder:
                        tool_sections.append(ladder)
                    tool_sections.append(code(f"Result the model saw: {o.get('kind')} ({oid[:12]}…)",
                                              projection, 3500 if ladder else 2000))
                else:
                    tool_sections.append(text("Observation", oid))
            d = drafts_by_call.get(t["id"])
            if d:
                payload_d = _obj(d["payload"]) or {}
                tool_sections.append(kv("Answer draft", generation=d["generation"], outcome=d["outcome"],
                                        phase=d["phase"]))
                if isinstance(payload_d, dict) and payload_d.get("answer_markdown"):
                    tool_sections.append(text("Draft text", payload_d["answer_markdown"]))
                viol = _obj(d.get("violations")) or []
                if viol:
                    tool_sections.append({"title": f"Violations ({len(viol)})", "type": "list", "items": [
                        f"{v.get('code')} — {v.get('message')}" for v in viol]})
            children.append(_node(
                f"tool-{index}-{n}", "tool", t["tool_name"],
                t["error_code"] or (t["phase"] or ""),
                status="error" if t["status"] == "error" else "ok", at=t["started_at"], ms=t["duration_ms"],
                sections=tool_sections))
        timeline.append((start, 1, node, children))

    # 5b. a run with no model turn is a deterministic workflow: what it produced
    made = data.get("made", [])
    if not windows and made:
        steps = [_node(f"made-{i}", "tool", o["kind"], o["producer"], status="ok", at=o["created_at"],
                       sections=[kv("Observation", id=o["id"], kind=o["kind"], producer=o["producer"],
                                    schema=o["schema_version"]),
                                 code("What a model would be shown", _obj(o.get("model_projection")), 2500),
                                 *( [code("Provenance", _obj(o.get("provenance")), 1500)] if o.get("provenance") else [] )])
                 for i, o in enumerate(made)]
        timeline.append((_dt(made[0]["created_at"]), 1, _node(
            "workflow", "workflow", "Deterministic workflow", f"{len(made)} observation(s), no model",
            status="ok", at=made[0]["created_at"], ms=_ms(made[0]["created_at"], made[-1]["created_at"]),
            sections=[kv("Workflow", lane=run["lane"], intent=run["intent"], observations=len(made)),
                      text("Note", "No model turn was made for this run; the rows below are what the "
                                   "predictor and the analysis steps wrote.")]), steps))

    # 6. the hard validator, once per run, after the last draft
    if drafts:
        rejected = [d for d in drafts if d["outcome"] == "rejected"]
        accepted = [d for d in drafts if d["outcome"] != "rejected"]
        status = "ok" if accepted and not rejected else ("warn" if accepted else "error")
        rows = []
        for d in drafts:
            viol = _obj(d.get("violations")) or []
            label = "rejected" if d["outcome"] == "rejected" else "accepted"
            rows.append(f"candidate {d['generation']} ({d['phase']}): {label}"
                        + (f" — {len(viol)} violation(s)" if viol else ""))
        sections = [kv("Drafts", submitted=len(drafts), rejected=len(rejected), accepted=len(accepted)),
                    {"title": "Candidates", "type": "list", "items": rows}]
        for d in rejected:
            viol = _obj(d.get("violations")) or []
            sections.append({"title": f"Candidate {d['generation']}: violations", "type": "list",
                             "items": [f"{v.get('code')} — {v.get('message')}" for v in viol]})
        last_draft = max(_dt(d["created_at"]) for d in drafts)
        timeline.append((last_draft, 2, _node(
            "validator", "gate", "Hard validator", f"{len(drafts)} draft(s), {len(rejected)} rejected",
            status=status, at=last_draft, sections=sections), []))

    # 7. the release gate
    if release:
        detail = _obj(release.get("detail")) or {}
        sections = [kv("Release", outcome=release["outcome"], released=_iso(release["released_at"]))]
        if isinstance(detail, dict):
            sections.append(code("Detail", {k: v for k, v in detail.items() if k != "reviews"}))
        status = {"reviewed": "ok", "fallback": "warn", "ungated": "warn", "withheld": "error"}.get(
            release["outcome"], "neutral")
        timeline.append((_dt(release["released_at"]), 3, _node(
            "release", "gate", "Release gate", release["outcome"], status=status,
            at=release["released_at"], sections=sections), []))
    elif state.get("claim_review"):
        timeline.append((_dt(run["ended_at"]) or _dt(run["created_at"]), 3, _node(
            "release", "gate", "Release gate", "no release row", status="neutral", at=run["ended_at"],
            sections=[code("Claim review state", state.get("claim_review"))]), []))

    # 8. the answer and the result
    if answer:
        claims = data.get("claims", [])
        sections = [kv("Answer", answer_id=answer["id"], schema=answer["schema_version"],
                       candidate=answer["candidate_generation"], fallback=bool(answer["is_fallback"]),
                       claims=len(claims)),
                    text("Answer text", answer["answer_markdown"], 4000)]
        if claims:
            sections.append({"title": "Claims", "type": "list", "items": [
                f"[{c['kind']}] {_cut(c['text'], 220)}" + (f"  ⟶ {c['field_path']}" if c.get('field_path') else "")
                for c in sorted(claims, key=lambda c: c["position"])]})
        lims = _obj(answer.get("limitations")) or []
        if lims:
            sections.append(chips("Limitations", [l.get("code", "?") if isinstance(l, dict) else l for l in lims]))
        post.append(_node("answer", "answer", "Answer",
                          "deterministic fallback" if answer["is_fallback"] else f"{len(claims)} claims",
                          status="warn" if answer["is_fallback"] else "ok", at=answer["created_at"],
                          sections=sections))

    total_all = sum(u.get("total_tokens") or ((u["input_tokens"] or 0) + (u["output_tokens"] or 0)) for u in usage)
    total_cache = sum(u["cache_read_tokens"] or 0 for u in usage)
    total_in = sum(u["input_tokens"] or 0 for u in usage)
    total_out = sum(u["output_tokens"] or 0 for u in usage)
    total_cost = sum(float(u["cost_amount"] or 0) for u in usage)
    result = data.get("run_result") or {}
    result_sections = [
        kv("Run", status=run["status"], failure_code=run["failure_code"], started=_iso(run["started_at"]),
           ended=_iso(run["ended_at"]), duration_ms=_ms(run["started_at"], run["ended_at"]),
           potentially_billed=bool(run["potentially_billed"])),
        kv("Totals", model_calls=len(usage), total_tokens=total_all, fresh_input_tokens=total_in,
           output_tokens=total_out, cache_read_tokens=total_cache,
           tool_calls=len(tools), cost_usd=f"{total_cost:.6f}"),
    ]
    if state:
        result_sections.append(kv("Decision state", stop_reason=state.get("stop_reason"),
                                  answer_outcome=state.get("answer_outcome"), revision=state.get("revision")))
    if result:
        result_sections.append(kv("Published result", disposition=result.get("disposition"),
                                  review_status=result.get("review_status"),
                                  policy=result.get("release_policy")))
    post.append(_node("result", "result", "Result", run["status"] + (f" · {run['failure_code']}" if run["failure_code"] else ""),
                      status={"completed": "ok", "failed": "error", "cancelled": "warn"}.get(run["status"], "neutral"),
                      # No duration: the node sits at the moment the run ended, and the whole
                      # run's time as its duration drew a bar that ran a full run-length past
                      # the end of the timeline. The run's time is in its "Run" section.
                      at=run["ended_at"], sections=result_sections))

    # layout: stages in one row, a turn's tool calls under it
    nodes, edges, main = [], [], []
    for node in pre:
        main.append((node, []))
    for _, _, node, children in sorted(timeline, key=lambda x: (x[0], x[1])):
        main.append((node, children))
    for node in post:
        main.append((node, []))
    previous = None
    for col, (node, children) in enumerate(main):
        node["col"], node["row"] = col, 0
        nodes.append(node)
        if previous:
            edges.append({"from": previous["id"], "to": node["id"], "kind": "flow"})
        previous = node
        before = node
        for row, child in enumerate(children, start=1):
            child["col"], child["row"] = col, row
            nodes.append(child)
            edges.append({"from": before["id"], "to": child["id"], "kind": "step"})
            before = child

    question_text = ""
    if message:
        question_text = " ".join(str((_obj(p["content"]) or {}).get("text", ""))
                                 for p in message.get("parts", []) if p["type"] == "text").strip()
    if answer:
        output = {"kind": "fallback" if answer["is_fallback"] else "answer", "text": answer["answer_markdown"]}
    elif run["failure_code"] or run["status"] == "failed":
        output = {"kind": "error", "text": run["failure_code"] or "the run failed without a recorded code"}
    else:
        output = {"kind": "none", "text": ""}
    summary = {
        "run_id": run["id"], "session_id": run["session_id"], "intent": run["intent"],
        "status": run["status"], "failure_code": run["failure_code"],
        "created_at": _iso(run["created_at"]), "duration_ms": _ms(run["started_at"], run["ended_at"]),
        "model_calls": len(usage), "tool_calls": len(tools),
        "tool_errors": sum(1 for t in tools if t["status"] == "error"),
        "input_tokens": total_in, "output_tokens": total_out, "total_tokens": total_all,
        "cache_read_tokens": total_cache, "cost_usd": round(total_cost, 6),
        "model": next((u["model_id"] for u in usage), None),
    }
    return {"summary": summary, "nodes": nodes, "edges": edges,
            "io": {"input": question_text, "output": output},
            "meta": [[k, "" if v is None else str(v)] for k, v in (
                ("run id", run["id"]), ("session", run["session_id"]), ("intent", run["intent"]),
                ("lane", run["lane"]), ("status", run["status"]), ("model", summary["model"]),
                ("started", _iso(run["started_at"])), ("ended", _iso(run["ended_at"])),
                ("run time", _ms(run["started_at"], run["ended_at"])),
                ("total tokens", total_all), ("model calls", len(usage)),
                ("tool calls", len(tools)), ("stop reason", state.get("stop_reason")),
                ("route reasons", ", ".join((decision or {}).get("reason_codes", []))
                 if isinstance(decision, dict) else None))]}
