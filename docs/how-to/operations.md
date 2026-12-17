# Operations

Use `status` for Compose health and `logs [service]` for recent logs. `down`
stops containers but retains PostgreSQL data. `backup` writes a compressed SQL
dump under ignored `backups/`; `restore <file>` requires typing `RESTORE` and
replaces the current database.

Before an upgrade: run `backup`, record the image/tag version, then run
`down`, update to a tagged release and run `up`. Roll back by checking out the
previous release tag and running `up`; restore the matching backup if a schema
change requires it. Keep `.env` and `.artifacts/` outside source-control.

The normal first run downloads approximately 1.1 GB of OCR weights and builds
CPU images. Do not run benchmark suites or parallel image builds on a small
machine. Subsequent offline starts work when images and `.artifacts/` are
already cached.

## The public stack

`up --public` is its own Compose project (`toxagent-public`) with its own
PostgreSQL and state volumes, so what its users store never shares a volume with
a development stack. Setting it up, and what the tunnel in front of it needs, is
in [public-local-backend.md](public-local-backend.md). The commands take the same
flag:

```bash
./bin/toxagent status --public
./bin/toxagent logs --public
./bin/toxagent backup --public   # needs the public PostgreSQL container running; writes backups/toxagent-public-<timestamp>.sql.gz
./bin/toxagent down --public     # stops the containers; the volumes remain
```

To see what `up --public` would run with before starting it:

```bash
python devops/ops/public_readiness.py
```

It asks Docker Compose to render the configuration, prints only the claim reviewer,
release gate and deadline settings and the published ports, and exits 1 when the
reviewer or gate resolves to off or a port is published on every interface. It starts
nothing, and `up --public` does not call it.

Two things that differ from the default stack:

* `backup` without the flag dumps the **default** project's database, not the
  public one.
* `restore <file>` has no `--public` form. It streams the archive into whichever
  project Compose selects, which is the default project unless
  `COMPOSE_PROJECT_NAME` says otherwise, so by default it does not reach the
  public database. `devops/ops/restore_drill.sh` proves that a dump restores onto
  a different, empty PostgreSQL and compares every table; it uses two throwaway
  containers and does not touch the public project. A `backup --public` dump
  (2026-11-12) and a cold copy of the public volume (2026-12-15) were each restored
  into a throwaway PostgreSQL 16 with no network and read back (48 tables, schema
  revision `0030_session_ai_model`); neither went through `./bin/toxagent restore`.
