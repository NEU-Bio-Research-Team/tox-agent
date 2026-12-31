# Configuration

Copying `.env.example` manually is supported, but `./bin/toxagent setup` is
the normal path and preserves all existing values.

| Variable | Required | Default | Secret | Restart |
|---|---:|---|---:|---:|
| `FRONTEND_PORT` | no | `8088` | no | yes |
| `POSTGRES_PASSWORD` | yes | generated | yes | yes |
| `TOXAGENT_STATIC_TOKENS` | local only | generated | yes | yes |
| `TOXAGENT_OIDC_ISSUER` | production | empty | no | yes |
| `TOXAGENT_OIDC_AUDIENCE` | production | empty | no | yes |
| `TOXAGENT_OIDC_JWKS_URL` | production | empty | no | yes |
| `TOXAGENT_OIDC_JWKS_CACHE_S` | no | `300` | no | yes |
| `TOXAGENT_OIDC_ROLES_CLAIM` | no | `roles` | no | yes |
| `TOXAGENT_LOG_LEVEL` | no | `INFO` | no | yes |
| `MODEL_ARTIFACTS_URI` | no | empty/local models | no | yes |
| `TOXOCR_CHECKPOINT_HOST_PATH` | yes | `.artifacts/toxocr` | no | yes |
| `TOXAGENT_ACCELERATOR` | no | `cpu` | no | yes |

For GPU, use `docker compose --project-directory . -f devops/compose/compose.yaml -f devops/compose/gpu.yaml up` only
after the host NVIDIA runtime has been verified.

## The agent

Set by `./bin/toxagent setup --agent` and read when the stack is started with
`devops/compose/agent.yaml` (`up --agent`, `up --public`). One provider, key and
model serve every user ([ADR 0015](../adr/0015-in-process-agent-runtime.md)).

| Variable | Required | Default | Secret | Restart |
|---|---:|---|---:|---:|
| `TOXAGENT_RUNTIME_KIND` | set by the overlay | `none` | no | yes |
| `TOXAGENT_PROVIDER_ID` | yes | empty | no | yes |
| `TOXAGENT_MODEL_ID` | yes | empty | no | yes |
| `TOXAGENT_LLM_API_KEY` | yes | empty | yes | yes |
| `TOXAGENT_LLM_BASE_URL` | for `openai_compatible` | the provider's | no | yes |
| `TOXAGENT_LLM_ALLOWED_MODELS` | no | only the default model | no | yes |
| `TOXAGENT_MAX_TOKENS_PER_TURN` | no | `1000000` | no | yes |
| `TOXAGENT_DAILY_RUNS_PER_USER` | no | `100` | no | yes |
| `TOXAGENT_DAILY_TOKENS_PER_USER` | no | `3000000` | no | yes |
| `TOXAGENT_DAILY_RUNS_WORKSPACE` | no | `1000` | no | yes |
| `TOXAGENT_DAILY_TOKENS_WORKSPACE` | no | `20000000` | no | yes |

`TOXAGENT_PROVIDER_ID` is one of `openrouter`, `openai`, `anthropic`, `google`
or `openai_compatible`. Only `openrouter` has been run against a real endpoint.
A deployment that asks for the agent without a provider, model or key does not
start.

A daily cap counts per UTC day and `0` removes it. A run is refused at admission
with `spend_cap_reached` once its user's or the workspace's day is used up;
predictions are not affected. Tokens are counted as the provider reports them,
so runs already admitted still finish. Set a spending limit at the provider too.

Production must replace the local static-token mechanism with an identity
provider and set `TOXAGENT_ENV=production`; static tokens are rejected there,
and so now is starting with no provider at all.

The three `TOXAGENT_OIDC_*` variables are required together. Setting some of
them is refused rather than partially applied: a verifier with an issuer but
no audience accepts a token the same provider minted for a different service,
and one with neither accepts a token from any provider whose key set it
fetches. The JWKS URL must be `https`.

There is no fallback. Production refuses to start without a provider, and no
secret this server holds verifies a user.

Key rotation needs no restart: the key set is cached for
`TOXAGENT_OIDC_JWKS_CACHE_S`, and a token whose `kid` is not in the cache
refetches immediately rather than failing until the cache expires.

## Browser sign-in

The frontend reads these at build time. They are public by definition — a
client id, a redirect URI, and endpoints the browser is about to navigate to.
There is no client secret, which is the point of PKCE: a browser cannot keep
one.

| Variable | Required | Default |
|---|---:|---|
| `VITE_OIDC_AUTHORIZATION_ENDPOINT` | with a provider | empty |
| `VITE_OIDC_TOKEN_ENDPOINT` | with a provider | empty |
| `VITE_OIDC_CLIENT_ID` | with a provider | empty |
| `VITE_OIDC_REDIRECT_URI` | no | this origin |
| `VITE_OIDC_SCOPE` | no | `openid profile email` |

The first three are required together; with any of them missing the app keeps
the paste-an-access-token gate, which is the right behaviour for local
development where the server accepts `TOXAGENT_STATIC_TOKENS`. A login form
pointing at a half-configured provider is worse than one that says what it
wants.

The token sent to the API is the provider's **access token**, not the id
token: the id token describes the user to the app, while the control plane's
audience check expects a token minted for the API. Sending the wrong one fails
at the server as an audience mismatch, which is that check working.

## Independent evidence (the evidence ladder)

The tool `assess_prediction_standing` asks ChEMBL and openFDA about the run's own
molecule ([evidence-standing.md](../agent-layer/evidence-standing.md)). It is on by
default and reaches the public services without a key.

| Variable | Default | Effect |
|---|---|---|
| `TOXAGENT_INDEPENDENT_EVIDENCE` | `on` | `off` removes the tool; nothing is sent to ChEMBL or openFDA |
| `TOXAGENT_CHEMBL_URL` | `https://www.ebi.ac.uk/chembl/api/data` | ChEMBL service root |
| `TOXAGENT_OPENFDA_URL` | `https://api.fda.gov` | openFDA service root |
| `TOXAGENT_INDEPENDENT_EVIDENCE_HOSTS` | `www.ebi.ac.uk,api.fda.gov` | Hosts a lookup may reach; a model cannot add one |
| `TOXAGENT_INDEPENDENT_EVIDENCE_TIMEOUT` / `_HARD_TIMEOUT` | `10` / `45` s | Connect and per-request budgets; ChEMBL needs the long one |
| `TOXAGENT_INDEPENDENT_EVIDENCE_SIMILARITY` | `70` | Neighbourhood floor in percent: a policy choice, recorded on every result |
| `TOXAGENT_INDEPENDENT_EVIDENCE_NEIGHBOURS` | `8` | At most this many neighbouring molecules are kept |

The structure (SMILES, InChIKey) is sent to ChEMBL in the request path; product
names are sent to openFDA. A case the researcher restricted to internal data sends
neither.

## Reviewed knowledge packs

`search_knowledge` retrieves from the packs shipped with the product
([ADR 0020](../adr/0020-knowledge-units-and-their-use.md)). Which of them a deployment serves is a mode:

| Variable | Default | Effect |
|---|---|---|
| `TOXAGENT_KNOWLEDGE_MODE` | `pilot` | `pilot` serves every pack except what was written for tests (K1 and five K4 figures that exist only to be refused); unapproved packs are served as previews and an answer citing one declares `knowledge_pack_not_approved`. `official` serves only approved packs (none is yet). `test` serves everything, fixtures included, and logs a warning: **never set it on a deployment** |

## Benchmark-only settings

These exist for TAB-Suite runs against a live stack and are never defaults.
Each is recorded in `GET /v1/system/effective-product`, so a manifest shows
when a run used them.

| Variable | Default | Effect |
|---|---|---|
| `TOXAGENT_RESEARCH_PROVIDER=snapshot` | `europepmc` | Serve frozen evidence instead of a network provider |
| `TOXAGENT_RESEARCH_SNAPSHOT_PATH` | empty | An `eval-fixture-v1` file (e.g. `backend/control/evals/fixtures/evidence-injection-canary.json`); refused if its content hash does not match |
| `TOXAGENT_RESEARCH_SNAPSHOT_FAULT` | empty | Inject `rate_limited`, `timeout`, `empty` or `unavailable` |
| `TOXAGENT_SEALED_TASKS_DIR` | empty | Where the eval runner reads the sealed pack; absent means `not_evaluated` |
| `TOXAGENT_IMAGE_DIGEST` | empty | Recorded in the eval manifest's `source` |

There are no rollout flags: they were retired on 2026-12-21 and `TOXAGENT_FLAG_*` variables are read by
nothing (see [Rollout flags in the running guide](../agent-layer/running.md)).

## Logs

One JSON object per line on stdout, carrying `ts`, `level`, `logger`,
`message`, and the `request_id` — plus `session_id` and `run_id` where the code
writing the line knows them. A client may send its own `X-Request-Id`, which is
echoed on the response, so a browser trace and a server log line join up; it
grants nothing, and is stripped to `[A-Za-z0-9._-]` and 64 characters before it
reaches a log line.

Credentials are scrubbed on the way out: bearer tokens, JWTs, `sk-`-style
provider keys, the password inside a connection URL, and the model API key and
database password registered at startup. The filter is on the root
handler, so a dependency that logs a URL is covered too. It is a second line of
defence and not a licence to log a credential.

Metrics are served at `GET /metrics` (Prometheus text) by the API; every metric is declared in
[`observability/METRICS.md`](metrics.md). Distributed trace spans
are not emitted yet: the per-run trace a benchmark grades is the
`eval-trace-v1` projection of the run API (`backend/control/evals/trace.py`).
