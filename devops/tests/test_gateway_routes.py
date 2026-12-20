"""The public gateway forwards the product API and the health probes, and nothing else (H4).

The gateway is the one door from outside this machine: a tunnel forwards a hostname to it, and
everything it does not forward answers 404 without reaching the control plane. Two layers:

* static checks on `devops/compose/gateway/nginx.conf`, which always run;
* the real nginx, the image the public overlay pins, in front of a stub upstream that echoes
  what reached it, probed with raw request lines so no client normalises the path first. It needs
  Docker; `TOXAGENT_REQUIRE_DOCKER_TESTS=1` (set in CI) turns "no Docker" from a skip into a failure.

Which paths reach the control plane is tested here. Who may call them is the control plane's job
(production mode refuses a static token and requires a configured identity provider), and is
tested with the control plane, not here.
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import socket
import subprocess
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONF = ROOT / "devops" / "compose" / "gateway" / "nginx.conf"
OVERLAY = ROOT / "devops" / "compose" / "public-local.yaml"

#: (raw request target, forwarded to the control plane?)
FORWARDED = ["/v1/", "/v1/sessions", "/v1/sessions/ses_x/events?stream=1", "/health/live", "/health/ready"]
GATEWAY_OWN = ["/gateway-healthz"]
REFUSED = [
    "/", "/metrics", "/metrics/", "/internal/mcp", "/internal/mcp/", "/docs", "/redoc", "/openapi.json",
    "/V1/sessions", "/health", "/health/", "/health/ready/", "/health/readyz", "/health/live/x",
    "/gateway-healthz/", "/admin", "/.env", "/v1x/sessions",
]
#: Raw targets that are only dangerous if something normalises them into a forbidden path.
TRAVERSAL = ["/v1/../metrics", "/v1/%2e%2e/metrics", "/v1/..%2fmetrics", "/v1/./../internal/mcp",
             "//metrics", "/%2e/metrics", "/v1/%2E%2E/docs"]


def _conf() -> str:
    return CONF.read_text()


def test_the_only_upstream_locations_are_the_api_and_the_two_health_probes():
    text = _conf()
    locations = re.findall(r"^\s*location\s+([^{]+?)\s*\{", text, re.MULTILINE)
    assert sorted(l.strip() for l in locations) == sorted(
        ["^~ /v1/", "= /health/live", "= /health/ready", "= /gateway-healthz", "/"])
    proxied = re.findall(r"^\s*proxy_pass\s+([^;]+);", text, re.MULTILINE)
    assert proxied == ["http://$control_plane:8000"] * 3


def test_everything_else_answers_404_without_a_proxy():
    block = re.search(r"location\s+/\s*\{(.*?)\}", _conf(), re.S).group(1)
    assert "return 404" in block and "proxy_pass" not in block


def test_the_prefix_location_is_not_a_regular_expression():
    assert "location ^~ /v1/" in _conf()
    assert not re.search(r"location\s+~", _conf()), "a regex location can reach what a prefix would not"


def test_the_gateway_is_the_only_service_the_overlay_publishes_and_only_on_loopback():
    text = OVERLAY.read_text()
    assert re.findall(r'"([^"]*:\$\{API_GATEWAY_PORT:-18080\}:8080)"', text) == ["127.0.0.1:${API_GATEWAY_PORT:-18080}:8080"]
    assert text.count("ports:") == 1


# --- the real nginx ---------------------------------------------------------------------

def _image() -> str:
    return re.search(r"image:\s*(nginx:[^\s]+)", OVERLAY.read_text()).group(1)


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _raw(port: int, target: str) -> tuple[int, str]:
    """One request line sent exactly as given. Returns (status, body)."""
    status, _, body = _raw_full(port, target)
    return status, body


def _raw_full(port: int, target: str) -> tuple[int, str, str]:
    """(status, header block, body) for one request line sent exactly as given."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn:
        conn.sendall(f"GET {target} HTTP/1.1\r\nHost: gateway.test\r\nConnection: close\r\n\r\n".encode())
        data = b""
        while chunk := conn.recv(65536):
            data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), head.decode(errors="replace"), body.decode(errors="replace")


@pytest.fixture(scope="module")
def gateway(tmp_path_factory):
    if not _docker_ready():
        if os.environ.get("TOXAGENT_REQUIRE_DOCKER_TESTS") == "1":
            pytest.fail("Docker is required here (TOXAGENT_REQUIRE_DOCKER_TESTS=1) and is not available")
        pytest.skip("Docker is not available; the static gateway checks still ran")
    tag = secrets.token_hex(4)
    net, upstream, gw = f"gwtest-net-{tag}", f"gwtest-up-{tag}", f"gwtest-gw-{tag}"
    work = tmp_path_factory.mktemp("gateway")
    (work / "upstream.conf").write_text(textwrap.dedent("""\
        server {
            listen 8000;
            location / { default_type text/plain; return 200 "UPSTREAM $request_uri"; }
        }
        """))
    image, port = _image(), _free_port()

    def docker(*args, check=True):
        return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)

    try:
        docker("network", "create", net)
        docker("run", "-d", "--rm", "--name", upstream, "--network", net, "--network-alias", "toxagent-control",
               "-v", f"{work / 'upstream.conf'}:/etc/nginx/conf.d/default.conf:ro", image)
        docker("run", "-d", "--rm", "--name", gw, "--network", net, "-p", f"127.0.0.1:{port}:8080",
               "-v", f"{CONF}:/etc/nginx/conf.d/default.conf:ro", image)
        for _ in range(60):
            try:
                if _raw(port, "/gateway-healthz")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            pytest.fail("the gateway did not come up:\n" + docker("logs", gw, check=False).stderr[-800:])
        yield port
    finally:
        docker("stop", "-t", "1", gw, upstream, check=False)
        docker("network", "rm", net, check=False)


@pytest.mark.parametrize("target", FORWARDED)
def test_the_api_and_the_health_probes_reach_the_control_plane_unchanged(gateway, target):
    status, body = _raw(gateway, target)
    assert (status, body) == (200, f"UPSTREAM {target}")


@pytest.mark.parametrize("target", GATEWAY_OWN)
def test_the_gateway_answers_its_own_probe_itself(gateway, target):
    assert _raw(gateway, target) == (200, "ok\n")


@pytest.mark.parametrize("target", REFUSED)
def test_every_other_path_is_a_404_that_never_reaches_the_control_plane(gateway, target):
    status, body = _raw(gateway, target)
    assert status == 404 and "UPSTREAM" not in body, (target, status, body)


@pytest.mark.parametrize("target", TRAVERSAL)
def test_a_path_that_would_climb_out_of_the_api_does_not_reach_a_forbidden_path(gateway, target):
    """Whatever nginx does with the encoded or dotted form, the control plane must not be asked
    for `/metrics`, `/internal/...` or `/docs`. Reaching the upstream under /v1/ untouched is fine."""
    status, body = _raw(gateway, target)
    reached = body.removeprefix("UPSTREAM ") if body.startswith("UPSTREAM ") else None
    assert reached is None or reached.startswith("/v1/") or reached.startswith("/health/"), (target, status, body)
    if reached is not None:
        # Raw, un-normalised, and still under the API prefix: the control plane decides what it is.
        assert reached == target, (target, reached)


def test_the_bare_api_prefix_is_only_redirected_to_its_slash_form(gateway):
    """nginx answers `/v1` with a 301 to `/v1/`, which is then the API. Found by running it: the
    expectation had been a plain 404. It never reaches the control plane itself."""
    status, head, body = _raw_full(gateway, "/v1")
    location = re.search(r"(?im)^location:\s*(\S+)", head)
    assert status == 301 and "UPSTREAM" not in body
    assert location and location.group(1).endswith("/v1/")
