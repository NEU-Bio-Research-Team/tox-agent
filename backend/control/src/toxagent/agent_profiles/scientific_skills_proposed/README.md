# Proposed scientific skills (not offered to any run)

Four skills the agent-layer design lists as "proposed": `prediction-discrepancy`,
`reason-from-theory`, `read-across-limits`, `research-dialogue`. They are written
as complete packages (same format as `../scientific_skills/`) but live here, not
there, on purpose.

`../scientific_skills/README.md` is explicit: a skill is promoted only after the
paired ablation on its `eval_set` (no skill / static / dynamic, same model, tools,
cases and budget) shows gain with no rise in unsupported claims, false
reassurance or false triggers, and the shipped catalogue's tests require every
manifest's `positive_tags` and `negative_tags` to name investigation cases that
exist. None of these four has such cases yet, and the ablation costs model
credit and an adjudicator, so they are not shipped as active, and a `draft` in the
shipped directory is still a skill a test treats as part of the catalogue.

What is already enforced in code, whether or not a skill is read (design: "quy tắc
bắt buộc nằm ở code"):

| Skill | Mandatory part, in code |
|---|---|
| `prediction-discrepancy` | the independent-evidence verdict, `assess_prediction_standing`; the six-state summary |
| `reason-from-theory` | `search_knowledge` (two purposes), `submit_theory_brief` (the contract), the principle-is-not-direct rule, the `background_not_measurement` limitation |
| `read-across-limits` | neighbours stay in their own rung and never set a verdict |
| `research-dialogue` | the what-if on a copy (`POST .../observations/{id}/what-if`), claim dependencies, the case's researcher values |

To promote one: write the investigation cases its tags name, run the paired
ablation, then move the directory into `../scientific_skills/` with
`status: active` and update the catalogue test's expected list.
