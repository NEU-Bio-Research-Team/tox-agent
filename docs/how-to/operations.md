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
./bin/toxagent backup --public   # the stack must be up; writes backups/toxagent-public-<timestamp>.sql.gz
./bin/toxagent down --public     # stops the containers; the volumes remain
```

Two things that differ from the default stack:

* `backup` without the flag dumps the **default** project's database, not the
  public one.
* `restore <file>` has no `--public` form. It restores into the default project's
  database, so a public backup cannot be restored with it, and restoring one into
  the public project has not been exercised. Until it has, treat a public backup
  as a copy to read, not a procedure that has been proven.
