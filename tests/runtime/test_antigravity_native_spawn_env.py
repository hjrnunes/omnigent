"""Tests for the ``antigravity-native`` spawn-env builder (agy over ``agy acp``).

The builder maps a session onto the generic ACP wrap's ``HARNESS_ACP_*`` vars
for each credential mode: the user's own agy login (subscription), a Gemini API
key or gateway (private ``--gemini_dir`` plus ACP ``authenticate``), and a
Databricks profile (the key-mode launch wrapped by the Gemini gateway).
Provider resolution for the credential itself is covered in
``tests/harnesses/antigravity_native/test_antigravity_native_credentials.py``.

Unit test: no subprocess spawn.
"""

from __future__ import annotations

import json
import shlex
import stat
import sys
from pathlib import Path

import pytest
import yaml

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.harness_startup_config import _harness_path_env_var
from omnigent.harnesses.antigravity_native import spawn_env
from omnigent.harnesses.antigravity_native.credentials import AntigravityCredentials
from omnigent.harnesses.antigravity_native.spawn_env import build_spawn_env
from omnigent.inner.datamodel import OSEnvSpec
from omnigent.spec.types import AgentSpec, ExecutorSpec
from tests._helpers.providers import isolate_provider_resolution

_AGY_PATH_ENV = _harness_path_env_var("antigravity-native")
_AMBIENT_ENV = (
    "GEMINI_API_KEY",
    "GOOGLE_GEMINI_BASE_URL",
    "ANTIGRAVITY_API_KEY",
    _AGY_PATH_ENV,
    _AGY_PATH_ENV.replace("OMNIGENT_", "HARNESS_", 1),
)


@pytest.fixture(autouse=True)
def agy_binary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolate config and data dirs and install a fake ``agy`` on the override path.

    :returns: The fake ``agy`` executable.
    """
    isolate_provider_resolution(monkeypatch, tmp_path / "config")
    monkeypatch.setenv("OMNIGENT_DATA_DIR", str(tmp_path / "data"))
    for name in _AMBIENT_ENV:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"OMNIGENT_{name}", raising=False)
    binary = tmp_path / "bin" / "agy"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    monkeypatch.setenv(_AGY_PATH_ENV, str(binary))
    return binary


def _spec(
    *,
    model: str | None = None,
    permission_mode: str | None = None,
    acp_auto_approve: object | None = None,
    os_env: OSEnvSpec | None = None,
) -> AgentSpec:
    config: dict[str, object] = {"harness": "antigravity-native"}
    if permission_mode is not None:
        config["permission_mode"] = permission_mode
    if acp_auto_approve is not None:
        config["acp_auto_approve"] = acp_auto_approve
    return AgentSpec(
        spec_version=1,
        name="agy-spawn-env",
        instructions="Test agent.",
        executor=ExecutorSpec(type="omnigent", model=model, config=config),
        os_env=os_env,
    )


def _argv(env: dict[str, str]) -> list[str]:
    return shlex.split(env["HARNESS_ACP_COMMAND"])


def _private_gemini_dir(tmp_path: Path) -> Path:
    return tmp_path / "data" / "antigravity" / "acp-api-key" / ".gemini"


def test_subscription_runs_plain_agy_acp_on_the_users_login(
    agy_binary: Path, tmp_path: Path
) -> None:
    """No configured key: plain ``agy acp``, no key vars, no ``authenticate``."""
    env = build_spawn_env(_spec())

    assert _argv(env) == [str(agy_binary), "acp"]
    assert env["HARNESS_ACP_NAME"] == "Antigravity CLI"
    assert "HARNESS_ACP_AUTH_METHOD" not in env
    assert "GEMINI_API_KEY" not in env
    passthrough = env["HARNESS_ACP_ENV_PASSTHROUGH"].split(",")
    assert "GEMINI_API_KEY" not in passthrough
    assert "GOOGLE_APPLICATION_CREDENTIALS" in passthrough
    assert not _private_gemini_dir(tmp_path).exists()


@pytest.mark.parametrize(
    ("base_url", "expected_base_url"),
    [
        (None, "https://generativelanguage.googleapis.com"),
        ("https://gateway.example/gemini/", "https://gateway.example/gemini"),
    ],
    ids=["api-key", "gateway"],
)
def test_api_key_and_gateway_use_a_private_gemini_dir_and_authenticate(
    monkeypatch: pytest.MonkeyPatch,
    agy_binary: Path,
    tmp_path: Path,
    base_url: str | None,
    expected_base_url: str,
) -> None:
    """A Gemini key moves agy's persisted sign-in choice out of ``~/.gemini``."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    if base_url is not None:
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base_url)

    env = build_spawn_env(_spec())

    gemini_dir = _private_gemini_dir(tmp_path)
    assert _argv(env) == [str(agy_binary), "acp", "--gemini_dir", str(gemini_dir)]
    assert stat.S_IMODE(gemini_dir.stat().st_mode) == 0o700
    assert env["HARNESS_ACP_AUTH_METHOD"] == "gemini-api-key"
    assert env["GEMINI_API_KEY"] == "fake-gemini-key"
    assert env["GOOGLE_GEMINI_BASE_URL"] == expected_base_url
    # The ACP spawn env is deny-by-default; only the credential pair is named.
    assert env["HARNESS_ACP_ENV_PASSTHROUGH"] == "GEMINI_API_KEY,GOOGLE_GEMINI_BASE_URL"
    assert "fake-gemini-key" not in env["HARNESS_ACP_COMMAND"]


def test_databricks_profile_wraps_the_key_launch_in_the_gemini_gateway(
    monkeypatch: pytest.MonkeyPatch, agy_binary: Path, tmp_path: Path
) -> None:
    """The gateway consumes the profile marker and owns the key for its agy child."""
    monkeypatch.setattr(
        "omnigent.harnesses.antigravity_native.credentials.resolve_antigravity_credentials",
        lambda: AntigravityCredentials(
            "omnigent-adapter-pending", "https://workspace.example.com", profile="dev"
        ),
    )

    env = build_spawn_env(_spec())

    gemini_dir = _private_gemini_dir(tmp_path)
    assert _argv(env) == [
        sys.executable,
        "-P",
        "-m",
        "omnigent.harnesses.antigravity_native.gateway",
        "--profile",
        "dev",
        "--",
        str(agy_binary),
        "acp",
        "--gemini_dir",
        str(gemini_dir),
    ]
    assert "OMNIGENT_AGY_DATABRICKS_PROFILE" not in env
    assert env["HARNESS_ACP_AUTH_METHOD"] == "gemini-api-key"
    assert env["HARNESS_ACP_ENV_PASSTHROUGH"].split(",") == [
        "DATABRICKS_CONFIG_FILE",
        "GEMINI_API_KEY",
        "GOOGLE_GEMINI_BASE_URL",
    ]


def test_spec_model_cwd_os_env_and_permission_mode_thread_through(tmp_path: Path) -> None:
    os_env = OSEnvSpec(type="local", cwd=str(tmp_path))
    env = build_spawn_env(
        _spec(model="gemini-4-neon-high", permission_mode="bypassPermissions", os_env=os_env),
        cwd=tmp_path / "workspace",
    )

    assert env["HARNESS_ACP_MODEL"] == "gemini-4-neon-high"
    assert env["HARNESS_ACP_CWD"] == str(tmp_path / "workspace")
    assert json.loads(env["HARNESS_ACP_OS_ENV"])["cwd"] == str(tmp_path)
    assert env["HARNESS_ACP_PERMISSION_MODE"] == "bypassPermissions"


def test_auto_approve_threads_through_and_rejects_non_booleans() -> None:
    """``acp_auto_approve: true`` sets the wrap's knob; other types are rejected."""
    env = build_spawn_env(_spec(acp_auto_approve=True))
    assert env["HARNESS_ACP_AUTO_APPROVE"] == "1"

    assert "HARNESS_ACP_AUTO_APPROVE" not in build_spawn_env(_spec(acp_auto_approve=False))

    with pytest.raises(OmnigentError) as error:
        build_spawn_env(_spec(acp_auto_approve="yes"))
    assert error.value.code == ErrorCode.INVALID_INPUT


def test_unset_optional_fields_leave_the_wrap_defaults() -> None:
    env = build_spawn_env(_spec())

    for name in (
        "HARNESS_ACP_MODEL",
        "HARNESS_ACP_CWD",
        "HARNESS_ACP_OS_ENV",
        "HARNESS_ACP_PERMISSION_MODE",
        "HARNESS_ACP_AUTO_APPROVE",
    ):
        assert name not in env


def test_config_command_override_replaces_the_agy_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``harness.antigravity-native.command`` picks the binary when no env override is set."""
    monkeypatch.delenv(_AGY_PATH_ENV)
    (tmp_path / "config" / "config.yaml").write_text(
        yaml.safe_dump({"harness": {"antigravity-native": {"command": "/opt/agy/bin/agy"}}})
    )

    assert _argv(build_spawn_env(_spec())) == ["/opt/agy/bin/agy", "acp"]


def test_missing_agy_names_the_official_installer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_AGY_PATH_ENV)
    monkeypatch.setattr("omnigent._platform.resolve_cli_binary", lambda *_a, **_k: None)

    with pytest.raises(OmnigentError) as error:
        build_spawn_env(_spec())

    assert error.value.code == ErrorCode.HARNESS_NOT_CONFIGURED
    assert "antigravity.google/cli/install.sh" in error.value.message


def test_runner_dispatches_antigravity_native_to_this_builder(agy_binary: Path) -> None:
    """The registry entry routes the runner's spawn env through the agy builder."""
    from omnigent.runner.app import _build_spawn_env_from_spec

    env = _build_spawn_env_from_spec(_spec(), "antigravity-native")

    assert env is not None
    assert _argv(env) == [str(agy_binary), "acp"]
    assert spawn_env.HARNESS == "antigravity-native"
