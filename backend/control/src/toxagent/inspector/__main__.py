"""``python -m toxagent.inspector`` — serve the run inspector on a loopback port.

Off by default and refused in production: it shows every user's questions and
answers, with nothing in front of it. Reading is enforced read-only by the
database connection (see ``store.read_only_engine``).
"""
from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from .app import create_inspector_app
from .store import read_only_engine

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m toxagent.inspector", description=__doc__.split("\n\n")[0])
    parser.add_argument("--database", default=os.environ.get("TOXAGENT_DATABASE_URL", ""),
                        help="database URL (default: TOXAGENT_DATABASE_URL)")
    parser.add_argument("--host", default=os.environ.get("TOXAGENT_INSPECTOR_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TOXAGENT_INSPECTOR_PORT", "8099")))
    args = parser.parse_args(argv)

    if os.environ.get("TOXAGENT_ENV", "development") == "production" \
            and os.environ.get("TOXAGENT_INSPECTOR_ALLOW_PRODUCTION") != "1":
        print("refusing to start: TOXAGENT_ENV=production shows every user's runs. "
              "Set TOXAGENT_INSPECTOR_ALLOW_PRODUCTION=1 only for a deliberate, local look.", file=sys.stderr)
        return 2
    if args.host not in LOOPBACK and os.environ.get("TOXAGENT_INSPECTOR_ALLOW_REMOTE") != "1":
        print(f"refusing to listen on {args.host}: it has no sign-in. Inside a container the host must be "
              "0.0.0.0, and then TOXAGENT_INSPECTOR_ALLOW_REMOTE=1 asserts the port is published on "
              "127.0.0.1 only.", file=sys.stderr)
        return 2
    if not args.database:
        print("no database: pass --database or set TOXAGENT_DATABASE_URL", file=sys.stderr)
        return 2

    app = create_inspector_app(read_only_engine(args.database))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
