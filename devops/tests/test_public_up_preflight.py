"""`up --public` refuses, before any container is started, a configuration it should not run.

H4 (docs/internal/recovery/decisions.md). The pure evaluator has its own tests
(test_public_readiness.py); these run the real wrapper in a scratch copy of the
repository, with `docker` replaced by a recorder that serves a rendered configuration,
and assert on what reached `docker`: no `up` or `build` after a refusal, the same Compose
arguments as the other `--public` commands, and nothing secret on the terminal.
Nothing here touches the real `.env` or starts a container.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRETS = ("sk-do-not-print-me", "hunter2", "super-secret-token")


def _rendered(*, reviewer="1", gate="1", draft="1", policy="strict-reviewed-v2",
              frontend_host=None, frontend=False):
    services = {
        "toxagent-control": {"environment": {
            "TOXAGENT_FLAG_ANSWER_DRAFT_V2": draft,
            "TOXAGENT_FLAG_CLAIM_REVIEWER_V1": reviewer,
            "TOXAGENT_FLAG_RELEASE_GATE_V1": gate,
            "TOXAGENT_RELEASE_POLICY": policy,
            "TOXAGENT_SECRET_ENCRYPTION_KEY": SECRETS[0],
            "POSTGRES_PASSWORD": SECRETS[1],
        }},
        "api-gateway": {"ports": [{"host_ip": "127.0.0.1", "published": "18080",
                                   "target": 8080}]},
    }
    if frontend:
        services["frontend"] = {"ports": [{"host_ip": frontend_host, "published": "8088",
                                           "target": 8080}]}
    return {"services": services}


@pytest.fixture
def public(tmp_path):
    """A scratch repository with the real wrapper, preflight and Compose files."""
    tree = tmp_path / "repo"
    (tree / "bin").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "bin" / "toxagent", tree / "bin" / "toxagent")
    (tree / "devops" / "ops").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "devops" / "ops" / "public_readiness.py",
                 tree / "devops" / "ops" / "public_readiness.py")
    shutil.copytree(REPO_ROOT / "devops" / "compose", tree / "devops" / "compose")

    opencode = tmp_path / "opencode"
    opencode.write_text('#!/usr/bin/env bash\necho 1.17.11\n')
    opencode.chmod(0o755)
    (tree / ".env").write_text(textwrap.dedent(f"""\
        POSTGRES_PASSWORD={SECRETS[1]}
        TOXAGENT_CAPABILITY_SECRET=x
        TOXAGENT_SECRET_ENCRYPTION_KEY={SECRETS[0]}
        TOXAGENT_STATIC_TOKENS={SECRETS[2]}:local-operator:operator
        TOXAGENT_OIDC_ISSUER=https://issuer.invalid
        TOXAGENT_OIDC_AUDIENCE=aud
        TOXAGENT_OIDC_JWKS_URL=https://issuer.invalid/jwks
        TOXAGENT_CORS_ALLOW_ORIGINS=https://frontend.invalid
        OPENCODE_BINARY_HOST_PATH={opencode}
        TOXOCR_CHECKPOINT_HOST_PATH=
        TOXOCR_CHECKPOINT_SHA256=
        """))

    bin_dir = tmp_path / "stub"
    bin_dir.mkdir()
    log = tmp_path / "docker-argv.log"
    rendered = tmp_path / "rendered.json"
    (bin_dir / "docker").write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        printf '%s\\n' "$*" >> {log}
        case " $* " in
          *" config --format json"*)
            if [[ -f {tmp_path}/render-fails ]]; then
              echo "invalid interpolation: {SECRETS[1]} in services.control.environment" >&2
              echo "{SECRETS[0]}" >&2
              exit 1
            fi
            cat {rendered}; exit 0 ;;
        esac
        exit 0
        """))
    (bin_dir / "docker").chmod(0o755)
    (bin_dir / "ss").write_text("#!/usr/bin/env bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env.pop("OPENCODE_BINARY_HOST_PATH", None)

    def run(*args, config=None, render_fails=False):
        rendered.write_text(json.dumps(config if config is not None else _rendered()))
        flag = tmp_path / "render-fails"
        flag.unlink(missing_ok=True)
        if render_fails:
            flag.write_text("1")
        log.unlink(missing_ok=True)
        return subprocess.run([str(tree / "bin" / "toxagent"), *args], cwd=tree, env=env,
                              capture_output=True, text=True, timeout=120)

    run.calls = lambda: log.read_text().splitlines() if log.exists() else []  # type: ignore[attr-defined]
    run.tree = tree  # type: ignore[attr-defined]
    return run


def _started_something(calls):
    return [c for c in calls if " up " in f" {c} " or " build " in f" {c} "]


def _no_secrets(result):
    for secret in SECRETS:
        assert secret not in result.stdout + result.stderr, secret


@pytest.mark.parametrize("override, expect", [
    ({"reviewer": "0"}, "CLAIM_REVIEWER_V1 is off"),
    ({"gate": "0"}, "RELEASE_GATE_V1 is off"),
    ({"draft": "0"}, "ANSWER_DRAFT_V2 is off"),
    ({"policy": "strict-reviewed-v1"}, "strict-reviewed-v2"),
    ({"policy": "legacy"}, "strict-reviewed-v2"),
    ({"frontend": True, "frontend_host": None}, "frontend publishes host port 8088 on 0.0.0.0"),
    ({"frontend": True, "frontend_host": "192.168.1.5"}, "not on loopback only"),
])
def test_a_configuration_that_needs_attention_starts_nothing(public, override, expect):
    result = public("up", "--public", config=_rendered(**override))
    assert result.returncode != 0
    assert expect in result.stdout, result.stdout
    assert "nothing was started" in result.stderr
    assert _started_something(public.calls()) == [], public.calls()
    _no_secrets(result)


def test_a_configuration_that_cannot_be_rendered_is_a_refusal_not_a_pass(public):
    result = public("up", "--public", render_fails=True)
    assert result.returncode != 0
    assert "cannot render" in result.stderr and "nothing was started" in result.stderr
    assert "docker compose config failed" in result.stderr
    assert _started_something(public.calls()) == []
    _no_secrets(result)


def test_a_clean_configuration_goes_on_to_the_next_check(public):
    """The preflight passes and the command moves on: the scratch tree has no OCR
    checkpoint, so `doctor` is what stops it, which is the proof it got that far."""
    result = public("up", "--public")
    assert "nothing needs attention" in result.stdout
    assert "OCR checkpoint missing" in result.stderr
    assert _started_something(public.calls()) == []
    _no_secrets(result)


def test_the_preflight_renders_with_the_arguments_up_would_use(public):
    public("status", "--public")
    (status,) = [c for c in public.calls() if " ps" in c]
    public("up", "--public")
    (config,) = [c for c in public.calls() if " config --format json" in c]
    used = config.split(" config --format json")[0]
    assert used == status.split(" ps")[0], (used, status)
    assert used.count("-f ") == 3 and "--project-name toxagent-public" in used


def test_the_standalone_check_still_runs_without_the_wrapper(public):
    public("status", "--public")  # leaves the stub's rendered configuration in place
    script = public.tree / "devops" / "ops" / "public_readiness.py"
    result = subprocess.run(["python3", str(script)], cwd=public.tree, capture_output=True,
                            text=True, timeout=60,
                            env={**os.environ, "PATH": f"{public.tree.parent}/stub:{os.environ['PATH']}"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "nothing needs attention" in result.stdout
