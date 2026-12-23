"""Reading a run's rows. The connection is read-only, enforced by the database.

PostgreSQL: every session starts with ``default_transaction_read_only=on``.
SQLite: the file is opened ``mode=ro``. A write is refused by the engine rather
than by this module's good behaviour.
"""
from __future__ import annotations

from datetime import timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from ..persistence import schema as t


def read_only_engine(url: str) -> AsyncEngine:
    if url.startswith("sqlite"):
        path = url.split(":///", 1)[1] if ":///" in url else ""
        if not path or path == ":memory:":
            raise ValueError("the inspector needs a database file, not an in-memory database")
        absolute = Path(path).expanduser().resolve()
        if not absolute.exists():
            raise FileNotFoundError(f"{absolute} does not exist")
        return create_async_engine(f"sqlite+aiosqlite:///file:{absolute}?mode=ro&uri=true")
    return create_async_engine(
        url, pool_size=2, max_overflow=0,
        connect_args={"server_settings": {"default_transaction_read_only": "on"}},
    )


def _utc(value) -> str | None:
    """ISO text in UTC; a naive timestamp (SQLite) is UTC by the product's convention."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _rows(result) -> list[dict[str, Any]]:
    return [dict(r._mapping) for r in result]


async def list_runs(engine: AsyncEngine, *, limit: int = 60, intent: str | None = None) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        query = select(t.runs).order_by(t.runs.c.created_at.desc()).limit(min(max(limit, 1), 200))
        if intent:
            query = query.where(t.runs.c.intent == intent)
        runs = _rows(await conn.execute(query))
        out = []
        totals: dict[str, tuple[int, int]] = {}
        if runs:
            for r in await conn.execute(
                select(t.runtime_usage_events.c.run_id, func.coalesce(func.sum(t.runtime_usage_events.c.total_tokens), 0),
                       func.count()).where(t.runtime_usage_events.c.run_id.in_([x["id"] for x in runs]))
                .group_by(t.runtime_usage_events.c.run_id)):
                totals[r[0]] = (int(r[1]), int(r[2]))
        for run in runs:
            question = ""
            if run["trigger_message_id"]:
                parts = _rows(await conn.execute(
                    select(t.message_parts).where(t.message_parts.c.message_id == run["trigger_message_id"])
                    .order_by(t.message_parts.c["index"])))
                for part in parts:
                    if part["type"] == "text":
                        content = part["content"]
                        question = (content.get("text") if isinstance(content, dict) else str(content)) or ""
                        break
                if not question:
                    for part in parts:
                        content = part["content"]
                        smiles = content.get("smiles") if isinstance(content, dict) else None
                        question = f"{part['type']}: {smiles}" if smiles else part["type"]
                        break
            out.append({
                "run_id": run["id"], "session_id": run["session_id"], "intent": run["intent"],
                "status": run["status"], "failure_code": run["failure_code"],
                "created_at": _utc(run["created_at"]),
                "duration_ms": (round((run["ended_at"] - run["started_at"]).total_seconds() * 1000)
                                if run["ended_at"] and run["started_at"] else None),
                "tokens": totals.get(run["id"], (0, 0))[0], "model_calls": totals.get(run["id"], (0, 0))[1],
                "question": question[:140],
            })
        return out


async def load_run(engine: AsyncEngine, run_id: str) -> dict[str, Any] | None:
    async with engine.connect() as conn:
        run = (await conn.execute(select(t.runs).where(t.runs.c.id == run_id))).first()
        if run is None:
            return None
        run = dict(run._mapping)
        data: dict[str, Any] = {"run": run}

        if run["trigger_message_id"]:
            msg = (await conn.execute(select(t.messages).where(t.messages.c.id == run["trigger_message_id"]))).first()
            if msg:
                message = dict(msg._mapping)
                message["parts"] = _rows(await conn.execute(
                    select(t.message_parts).where(t.message_parts.c.message_id == message["id"])
                    .order_by(t.message_parts.c["index"])))
                data["message"] = message

        def by_run(table):
            return select(table).where(table.c.run_id == run_id)

        snap = (await conn.execute(by_run(t.run_configuration_snapshots))).first()
        data["snapshot"] = dict(snap._mapping) if snap else {}
        data["events"] = _rows(await conn.execute(by_run(t.event_outbox).order_by(t.event_outbox.c.sequence)))
        data["tool_calls"] = _rows(await conn.execute(by_run(t.tool_calls)))
        data["usage"] = _rows(await conn.execute(by_run(t.runtime_usage_events)))
        data["drafts"] = _rows(await conn.execute(by_run(t.answer_drafts)))
        rel = (await conn.execute(by_run(t.answer_releases))).first()
        data["release"] = dict(rel._mapping) if rel else None
        res = (await conn.execute(by_run(t.run_results))).first()
        data["run_result"] = dict(res._mapping) if res else None
        st = (await conn.execute(by_run(t.decision_support_states))).first()
        data["decision_state"] = dict(st._mapping) if st else None

        answer = (await conn.execute(
            by_run(t.answers).order_by(t.answers.c.created_at.desc()))).first()
        if answer:
            data["answer"] = dict(answer._mapping)
            data["claims"] = _rows(await conn.execute(
                select(t.claims).where(t.claims.c.answer_id == data["answer"]["id"])))

        data["made"] = _rows(await conn.execute(
            select(t.observations.c.id, t.observations.c.kind, t.observations.c.producer,
                   t.observations.c.schema_version, t.observations.c.created_at,
                   t.observations.c.model_projection, t.observations.c.provenance)
            .where(t.observations.c.run_id == run_id).order_by(t.observations.c.created_at).limit(40)))

        binding_ids = {u["runtime_binding_id"] for u in data["usage"] if u["runtime_binding_id"]}
        if run["runtime_binding_id"]:
            binding_ids.add(run["runtime_binding_id"])
        data["bindings"] = {}
        if binding_ids:
            data["bindings"] = {b["id"]: b for b in _rows(await conn.execute(
                select(t.runtime_bindings).where(t.runtime_bindings.c.id.in_(binding_ids))))}

        obs_ids: set[str] = set()
        for call in data["tool_calls"]:
            ids = call["observation_ids"]
            if isinstance(ids, str):
                import json
                ids = json.loads(ids or "[]")
            obs_ids.update((ids or [])[:4])
        data["observations"] = {}
        if obs_ids:
            data["observations"] = {o["id"]: o for o in _rows(await conn.execute(
                select(t.observations.c.id, t.observations.c.kind, t.observations.c.model_projection)
                .where(t.observations.c.id.in_(obs_ids))))}
        return data
