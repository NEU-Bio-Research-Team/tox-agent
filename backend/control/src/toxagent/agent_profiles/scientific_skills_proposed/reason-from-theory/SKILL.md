---
name: reason-from-theory
description: Use when no comparable measurement of this compound exists and the researcher still wants something to think with - what the prediction could mean, what could explain it, what would settle it. Builds a theory brief from reviewed principles instead of inventing a mechanism or stopping. Not when a comparable measurement exists (read the verdict), and not for a question that only asks for a stored value.
---

# Reason from theory without borrowing a measurement

You have a prediction and no measurement of this compound. A reading is worth
offering only if you can say what published principle makes it possible, what
you must assume to apply it here, and what would show it wrong.

## Steps

1. Say what is actually observed: the stored score and label, nothing more.
2. `search_knowledge` with purpose `principle` and the assay or method in your
   words (it need not name the compound). Read the passages you will lean on
   with `get_evidence_record`; each carries what it may and may not support.
3. Ask `about_subject` too, once. An empty answer is an answer: say that no pack
   holds a record about this compound.
4. `submit_theory_brief`: one hypothesis per genuinely different reading, at most
   three, each with its principle, the assumptions that bridge it to this
   compound, the competing reading if there is one, what is not concluded, and
   the one question that would change the assessment. Do not add a second reading
   to fill the shape.

## Do not

- State a principle as this compound's property, or a hypothesis as a finding.
- Let a passage change the model's score or the verdict.
- Fill a missing step. Name it as a gap; the server draws it as one.
- Treat a pack marked not approved as settled: say it is a pilot source.
