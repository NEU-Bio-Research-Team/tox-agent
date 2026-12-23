"""The inspector's web app: GET only, one run at a time, no state of its own."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncEngine

from .flow import build_flow
from .store import list_runs, load_run

STATIC = Path(__file__).resolve().parent / "static"

#: The viewer is served on a loopback port with no sign-in, which a web page you
#: have open elsewhere could otherwise reach by pointing a hostname at 127.0.0.1
#: (DNS rebinding). Naming the host closes that.
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}

CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _hostname(header: str) -> str:
    """The host part of a ``Host`` header, without the port."""
    if header.startswith("["):
        return header.split("]")[0] + "]"
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def create_inspector_app(engine: AsyncEngine, *, extra_hosts: frozenset[str] = frozenset()) -> FastAPI:
    app = FastAPI(title="ToxAgent run inspector", docs_url=None, redoc_url=None, openapi_url=None)
    allowed = ALLOWED_HOSTS | set(extra_hosts)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = _hostname(request.headers.get("host") or "")
        if host not in allowed:
            return JSONResponse({"error": "host not allowed"}, status_code=403)
        if request.method not in ("GET", "HEAD"):
            return JSONResponse({"error": "read only"}, status_code=405)
        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "read_only": True}

    def out_of_date(exc: Exception) -> HTTPException:
        # The tables are the ones this build writes. An older database (a run
        # before the last migrations) lacks some of them; say so instead of a 500.
        return HTTPException(409, "the database schema is older than this build: "
                                  "run the migrations (alembic upgrade head), then reload. "
                                  + str(exc.orig)[:120])

    @app.get("/api/runs")
    async def runs(limit: int = 60, intent: str | None = None) -> dict:
        try:
            return {"runs": await list_runs(engine, limit=limit, intent=intent)}
        except (OperationalError, ProgrammingError) as exc:
            raise out_of_date(exc) from exc

    @app.get("/api/runs/{run_id}/flow")
    async def flow(run_id: str) -> dict:
        try:
            data = await load_run(engine, run_id)
        except (OperationalError, ProgrammingError) as exc:
            raise out_of_date(exc) from exc
        if data is None:
            raise HTTPException(404, "run not found")
        return build_flow(data)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/static/{name}")
    async def static(name: str) -> FileResponse:
        path = (STATIC / name).resolve()
        if path.parent != STATIC.resolve() or not path.is_file():
            raise HTTPException(404)
        media = {".js": "text/javascript", ".css": "text/css"}.get(path.suffix, "application/octet-stream")
        return FileResponse(path, media_type=media)

    return app
