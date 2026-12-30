"""``RunContext`` lives in its own module, and the envelope codec no longer needs the scheduler (model-council review 2026-12-30).

``scheduler.py`` defined ``RunContext`` and imported the codec; the codec imported
``RunContext`` back from the scheduler inside a function, with a comment explaining
the cycle. The class is a plain description of a run's input, so it moved to
``application/runs/context.py`` and both sides import it from there. The old import
path keeps working: a run context is imported from the scheduler in many places.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

from toxagent.application.policy import Actor
from toxagent.application.runs import context as context_module
from toxagent.application.runs import envelope, scheduler
from toxagent.domain.run import Intent
from toxagent.domain.subject import pending_analysis_binding


def test_the_scheduler_still_exports_the_same_class():
    assert scheduler.RunContext is context_module.RunContext


def test_the_envelope_codec_does_not_import_the_scheduler():
    program = textwrap.dedent(
        """
        import sys
        import toxagent.application.runs.envelope  # noqa: F401
        assert "toxagent.application.runs.scheduler" not in sys.modules, (
            "the codec pulled the scheduler in"
        )
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program], capture_output=True, text=True,
        env={"PYTHONPATH": str(_src_root())},
    )
    assert result.returncode == 0, result.stderr


def _src_root():
    from pathlib import Path

    import toxagent

    return Path(toxagent.__file__).resolve().parent.parent


def _context(**overrides) -> context_module.RunContext:
    return context_module.RunContext(
        actor=Actor(subject_id="user-1", roles=frozenset({"expert"})),
        session_id="ses_x", run_id="run_x", intent=Intent.DECISION_SUPPORT,
        text="q", explanation_targets=(("tox21", "NR-AR"), ("herg", None)),
        **overrides,
    )


def test_a_context_without_a_subject_is_written_as_a_v1_envelope_and_round_trips():
    original = _context()

    written = envelope.to_envelope(original)

    assert written["v"] == envelope.LEGACY_ENVELOPE_VERSION == 1
    assert envelope.from_envelope(written) == original


def test_a_context_with_a_subject_is_written_as_v2_and_round_trips():
    subject = pending_analysis_binding("CCO").to_dict()
    original = _context(subject=subject)

    written = envelope.to_envelope(original)

    assert written["v"] == envelope.SUBJECT_ENVELOPE_VERSION == 2
    assert written["subject"] == subject
    assert envelope.from_envelope(written) == original
