# ToxAgent recovery, Phase 5: operations and supply chain

Stacked on Phase 4 ([phase-4.md](phase-4.md), PR #89). Plan: [plan.md](plan.md).
Branch `recovery/phase-5`, 2026-12-17. No dependency, deployment or running service
was changed; the public stack stayed down.

## 1. Dependabot: triaged, nothing bumped

110 open alerts on 18 packages (5 critical, 55 high), 80 npm and 30 pip.
[supply-chain.md](supply-chain.md) sorts them by what they touch and says why none was
changed: anything under `frontend/**` redeploys the live site when it merges, and the
model packages (`torch`, `transformers`) and the PDF renderer are pinned on purpose,
with parity evidence available for torch 2.6.0 and 2.11.0 only.

## 2. Restore drills: the backups work

| Drill | Result |
|---|---|
| `devops/ops/restore_drill.sh`, run unchanged (PostgreSQL 16-alpine) | **PASSED**: dump from a migrated, populated source restored onto an empty instance, every table compared, schema head `0030_session_ai_model`, state volume survived a container recreate. Cleaned up its own containers. |
| The Phase 0 **cold copy** of the public volume, extracted into a fresh volume and started in `postgres:16-alpine` (no network, no published port, 400 MB) | Started after a clean shutdown (`2026-11-13 12:09:24 UTC`, no crash recovery), **48 tables**, revision **`0030_session_ai_model`** (the repository's head), `pg_dump` of it is 287 KB gzip. |
| The real **`backup --public` dump** (`backups/toxagent-public-20261112205346.sql.gz`, 9 KB) restored into a fresh PostgreSQL 16 with `ON_ERROR_STOP=1` | Completed; 48 tables, same revision. |

Only structure was read: counts and the schema revision. No user data was printed.
Every drill container and volume was removed; the two original `toxagent-public_*`
volumes and the backup directory are untouched. None of this went through
`./bin/toxagent restore`, which has no `--public` form (see `operations.md`).

## 3. A read-only look at what the public stack would run with

`devops/ops/public_readiness.py` renders the stack's configuration through Compose and
prints only the claim reviewer, release gate and deadline settings and the published
ports (7 unit tests; a mutation that prints the whole environment fails one of them).
Run here, today:

```
TOXAGENT_FLAG_ANSWER_DRAFT_V2      on
TOXAGENT_FLAG_CLAIM_REVIEWER_V1    off
TOXAGENT_FLAG_RELEASE_GATE_V1      off
TOXAGENT_RUN_DEADLINE_S            1800     TOXAGENT_TURN_DEADLINE_S   1500
api-gateway  127.0.0.1:18080 -> 8080
frontend     0.0.0.0:8088   -> 8080   ALL INTERFACES        (exit 1)
```

That is Phase 0's H4, now one command and reproducible. It is **not** wired into
`./bin/toxagent up --public`; whether it should refuse to start is the owner's decision.

## 4. Review

The Phase 4 limit on Codex's quota still applied. The new script and its tests had no
second reader; the claims in `supply-chain.md` that are not counts (reachability of the
transitive packages, what torch loads) are stated as not checked.

## Not done

Any dependency change; wiring the readiness check into `up --public`; a Dependabot
configuration; running a restore through `./bin/toxagent restore` against the public
project.
