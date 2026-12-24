# Skill candidates

Skill packages written but **not shipped**: `agent_profiles/scientific_skills`
holds only skills that passed their paired ablation (see its README: "Every
change is a release"), and `tests/unit/test_skill_catalog.py` pins that list.

A candidate here is a full package (`SKILL.md`, `skill.manifest.json`,
`references/`). To measure it, copy the directory into a scratch copy of
`agent_profiles/scientific_skills`, set its manifest `status` to `active`, and
point a run at the copy with `TOXAGENT_PROFILES_DIR`. To promote it, move it into
`agent_profiles/scientific_skills`, add its id to the list in
`test_the_shipped_catalog_loads_and_every_skill_is_active`, and record the
ablation result next to the version bump.

## assess-prediction-standing (0.1.0)

Teaches the use of `assess_prediction_standing`: the order of the evidence ladder,
how to add literature values and mechanism records on a second call, and the words
each outcome allows. The product does not depend on it: the tool's own result
carries `may_say` / `must_not_say`, and the goal contract names the question.
What the skill adds is the *reading* guidance (transcribing a value, retrieving
mechanism records, wording a proposal), which is exactly what the ablation should
test. Not yet run.
