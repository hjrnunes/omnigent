"""Spawn-env builder for ``antigravity-native``: the Antigravity CLI over ACP.

The harness runs the user-installed, unmodified ``agy`` binary as ``agy acp``
through the generic ACP wrap (:mod:`omnigent.inner.acp_harness`). This module
only maps the session onto that wrap's ``HARNESS_ACP_*`` variables:

* **Subscription** (no Gemini credential configured): ``agy acp`` keeps the
  user's own Antigravity login and ``~/.gemini`` customizations.
* **API key / gateway**: agy runs against a private ``--gemini_dir`` so its
  persisted ACP sign-in choice never replaces the user's login, and the wrap
  sends ACP ``authenticate`` with ``gemini-api-key`` before ``session/new``.
* **Databricks**: the API-key launch is wrapped by the session-owned Gemini
  gateway, which supplies the key and endpoint to its agy child.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from omnigent.errors import ErrorCode, OmnigentError

HARNESS = "antigravity-native"
API_KEY_AUTH_METHOD = "gemini-api-key"
_AGY_LABEL = "Antigravity CLI"
# gcloud ADC selectors (paths and project ids, not secrets) a saved Agent
# Platform sign-in reads; the ACP spawn env drops them unless named.
_ADC_SELECTOR_ENV = (
    "AGY_ADC_AUTH",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_QUOTA_PROJECT",
    "CLOUDSDK_CONFIG",
    "CLOUDSDK_ACTIVE_CONFIG_NAME",
)
_AGY_INSTALL_HINT = (
    "Install the Antigravity CLI with its official installer:\n"
    "  curl -fsSL https://antigravity.google/cli/install.sh | bash\n"
    "Then sign in once by running `agy`, or configure a Gemini API key with `omnigent setup`."
)


def agy_binary_path() -> str:
    """Return the ``agy`` executable: env override, then config, then PATH.

    :raises OmnigentError: ``HARNESS_NOT_CONFIGURED`` when agy is not installed.
    """
    from omnigent._platform import resolve_cli_binary
    from omnigent.harness_startup_config import (
        _harness_path_env_var,
        config_harness_path_override,
    )
    from omnigent.onboarding.provider_config import load_config

    env_var = _harness_path_env_var(HARNESS)
    configured = config_harness_path_override(HARNESS, load_config())
    if configured is not None:
        return configured
    resolved = resolve_cli_binary("agy", env_var=env_var)
    if resolved is None:
        raise OmnigentError(
            f"The Antigravity CLI (agy) was not found on PATH or via {env_var}.\n"
            f"{_AGY_INSTALL_HINT}",
            code=ErrorCode.HARNESS_NOT_CONFIGURED,
        )
    return resolved


def api_key_gemini_dir() -> Path:
    """Private agy state dir for API-key launches, separate from ``~/.gemini``."""
    from omnigent.process_logging import data_dir

    return data_dir() / "antigravity" / "acp-api-key" / ".gemini"


def build_spawn_env(
    spec: Any,  # type: ignore[explicit-any]  # AgentSpec; typed loosely to keep this import-light
    *,
    cwd: Path | None = None,
    workdir: Path | None = None,  # noqa: ARG001 — signature parity with core's builders
) -> dict[str, str]:
    """Map an agent spec onto the ``HARNESS_ACP_*`` vars for ``agy acp``.

    :param spec: The agent spec.
    :param cwd: Session workspace; ``None`` lets the wrap fall back to
        ``OMNIGENT_RUNNER_WORKSPACE``.
    :param workdir: The bundle's on-disk path. Unused.
    :returns: Env-var overrides for the harness process spawn.
    :raises OmnigentError: When agy is missing or the saved Gemini
        configuration needs repair through setup.
    """
    from omnigent.harnesses.antigravity_native.credentials import resolve_antigravity_credentials
    from omnigent.harnesses.antigravity_native.gateway import wrap_agy_gateway_launch
    from omnigent.runtime.workflow import _resolve_spec_model, _serialize_os_env

    try:
        credentials = resolve_antigravity_credentials()
    except OmnigentError as exc:
        if exc.code != ErrorCode.INVALID_INPUT:
            raise
        raise OmnigentError(
            exc.message + " Run omni setup on the host to repair the Gemini configuration.",
            code=ErrorCode.HARNESS_NOT_CONFIGURED,
        ) from None

    argv = [agy_binary_path(), "acp"]
    env: dict[str, str] = {"HARNESS_ACP_NAME": _AGY_LABEL}
    model = _resolve_spec_model(spec)
    if credentials is not None:
        gemini_dir = api_key_gemini_dir()
        gemini_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        argv.extend(["--gemini_dir", str(gemini_dir)])
        env.update(credentials.environment())
        # Consumes the Databricks profile marker; the gateway then owns the key.
        argv = wrap_agy_gateway_launch(argv, env)
        # The ACP spawn env is deny-by-default, so name every credential var.
        passthrough = {name for name in credentials.environment() if name in env}
        if credentials.profile is not None:
            passthrough.add("DATABRICKS_CONFIG_FILE")
        env["HARNESS_ACP_ENV_PASSTHROUGH"] = ",".join(sorted(passthrough))
        env["HARNESS_ACP_AUTH_METHOD"] = API_KEY_AUTH_METHOD
        if model is None:
            model = credentials.model
    else:
        env["HARNESS_ACP_ENV_PASSTHROUGH"] = ",".join(_ADC_SELECTOR_ENV)
    env["HARNESS_ACP_COMMAND"] = shlex.join(argv)
    if model:
        env["HARNESS_ACP_MODEL"] = model
    if cwd is not None:
        env["HARNESS_ACP_CWD"] = str(cwd)
    os_env_payload = _serialize_os_env(spec.os_env)
    if os_env_payload is not None:
        env["HARNESS_ACP_OS_ENV"] = os_env_payload
    config = spec.executor.config or {}
    permission_mode = config.get("permission_mode")
    if permission_mode is not None:
        env["HARNESS_ACP_PERMISSION_MODE"] = str(permission_mode)
    auto_approve = config.get("acp_auto_approve")
    if auto_approve is not None and not isinstance(auto_approve, bool):
        raise OmnigentError(
            "executor.config.acp_auto_approve must be a boolean", code=ErrorCode.INVALID_INPUT
        )
    if auto_approve:
        env["HARNESS_ACP_AUTO_APPROVE"] = "1"
    return env
