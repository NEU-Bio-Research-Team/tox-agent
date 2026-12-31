"""Tox21 task names as a key, not as text (PR E of the K1-K5 plan).

A question can name a task as ``NR-AR``, ``nr_ar`` or ``NR AR``; a pack tags a passage ``nr_ar``.
Matching them by how alike the strings look is how ``topics=["NR-AR"]`` found nothing while
``topics=["nr_ar"]`` ranked examples above the assay's own description. Here a topic is reduced to
one form first, and ``NR-AR-LBD`` stays its own task: it is a different assay and ``NR-AR`` must
never be read as a prefix of it.
"""
from __future__ import annotations

import re
from typing import Final

_SEPARATORS = re.compile(r"[\s\-_/]+")


def topic_key(topic: str) -> str:
    """One spelling for a topic: lower case, words joined by ``_``."""
    return _SEPARATORS.sub("_", topic.strip().lower()).strip("_")


#: The twelve Tox21 tasks of ``tox21-12task-v1``. This package sits below ``predictor`` in the layer
#: order and cannot import its contract, so the names are written here and a test holds them equal to
#: ``predictor.contract.TOX21_TASKS``.
TASKS: Final[tuple[str, ...]] = (
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
)

#: The twelve tasks by their key (``nr_ar_lbd``), mapped to the name the product serves.
TASK_BY_KEY: Final[dict[str, str]] = {topic_key(task): task for task in TASKS}


def task_of(topic: str) -> str | None:
    """The Tox21 task a topic names, in the product's spelling, or ``None``."""
    return TASK_BY_KEY.get(topic_key(topic))


#: A passage that *defines* an assay (the description and protocol record of the source) as opposed to
#: one a curator wrote about it. The convention is the pack's own locator: ``description:*`` and
#: ``protocol`` come from the record, ``curation:*`` are drafted examples.
_DEFINITION_POSITIONS = ("description:", "protocol")


def is_definition(locator: str) -> bool:
    return locator.startswith(_DEFINITION_POSITIONS)
