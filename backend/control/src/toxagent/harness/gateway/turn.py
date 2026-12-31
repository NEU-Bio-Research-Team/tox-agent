"""What preparing a turn decided, handed to the phases that follow it.

Preparing a turn builds the prompt and, along the way, settles three things the
later phases need: the run's goal contract (its budget and the tools it may use),
the route the question was given, and the references a repair turn can act on.
They used to be written into three dicts on the gateway, keyed by run id, and read
back by whichever phase wanted them; the gateway outlives every run, so a turn that
failed part-way left its entries behind, and nothing at a call site said which phase
needed which. A ``PreparedTurn`` is one value: preparation returns it, and each
phase that reads any of it is given it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping


@dataclass(frozen=True)
class PreparedTurn:
    system_prompt: str
    profile: str
    deadline: datetime
    instructions_hash: str | None = None
    #: The run's goal contract as it is stored (#69). Empty for an intent that has none.
    contract: Mapping[str, Any] = field(default_factory=dict)
    #: The route decision the turn read (#68); ``None`` for an intent that is not routed.
    route: Any | None = None
    #: The pinned references a repair turn can act on.
    repair_pins: tuple = ()

    @property
    def budget(self) -> Mapping[str, Any]:
        """The budget the contract admitted; empty when the run has no contract."""
        return self.contract.get("budget") or {}
