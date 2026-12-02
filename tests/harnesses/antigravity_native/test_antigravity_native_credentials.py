"""Setup-to-launch credential tests using isolated config and fake secrets."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.harnesses.antigravity_native.credentials import (
    antigravity_credentials_ready,
    resolve_antigravity_credentials,
)
from omnigent.harnesses.antigravity_native.spawn_env import build_spawn_env
from omnigent.onboarding import secrets
from omnigent.onboarding.configure_models import build_gateway_provider_entry
from omnigent.onboarding.gemini_gateway import GEMINI_API_BASE_URL, validate_gemini_base_url
from omnigent.spec.types import AgentSpec, ExecutorSpec

_CREDENTIAL_ENV = ("GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL")


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("OMNIGENT_DISABLE_KEYRING", "1")
    for key in ("GEMINI_API_KEY", "ANTIGRAVITY_API_KEY", "GOOGLE_GEMINI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
        monkeypatch.delenv(f"OMNIGENT_{key}", raising=False)
    monkeypatch.setattr(
        "omnigent.harnesses.antigravity_native.spawn_env.agy_binary_path", lambda: "/test/agy"
    )
    monkeypatch.setattr(
        "omnigent.harnesses.antigravity_native.spawn_env.api_key_gemini_dir",
        lambda: tmp_path / "acp-api-key" / ".gemini",
    )
    monkeypatch.setattr("omnigent.onboarding.gemini_auth.gemini_login_detected", lambda: False)


def launch_env(model: str | None = None) -> dict[str, str]:
    spec = AgentSpec(
        spec_version=1,
        name="agy-credentials",
        instructions="Test agent.",
        executor=ExecutorSpec(
            type="omnigent", model=model, config={"harness": "antigravity-native"}
        ),
    )
    return build_spawn_env(spec)


def credential_env(env: dict[str, str]) -> dict[str, str]:
    return {name: env[name] for name in _CREDENTIAL_ENV if name in env}


def save_provider(tmp_path: Path, *, ref: str = "keychain:gateway") -> None:
    entry = build_gateway_provider_entry(
        "https://gateway.example/gemini/",
        ref,
        families=["gemini"],
        models={"gemini": "Gemini 3.1 Pro (High)"},
    )
    entry["default"] = ["gemini"]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"providers": {"gateway": entry}}))


def test_saved_gateway_drives_launch(tmp_path: Path) -> None:
    secrets.store_secret("gateway", "gateway-fake-key")
    save_provider(tmp_path)
    assert antigravity_credentials_ready()
    env = launch_env()
    assert credential_env(env) == {
        "GEMINI_API_KEY": "gateway-fake-key",
        "GOOGLE_GEMINI_BASE_URL": "https://gateway.example/gemini",
    }
    assert env["HARNESS_ACP_MODEL"] == "Gemini 3.1 Pro (High)"
    assert env["HARNESS_ACP_AUTH_METHOD"] == "gemini-api-key"
    assert "gateway-fake-key" not in env["HARNESS_ACP_COMMAND"]
    assert "gateway-fake-key" not in repr(resolve_antigravity_credentials())


def test_explicit_model_wins(tmp_path: Path) -> None:
    secrets.store_secret("gateway", "fake-key")
    save_provider(tmp_path)
    assert launch_env("Gemini 3.8 Flash (Low)")["HARNESS_ACP_MODEL"] == "Gemini 3.8 Flash (Low)"


def test_selected_provider_keeps_credential_and_endpoint_together(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secrets.store_secret("gateway", "configured-key")
    save_provider(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "ambient-key")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://ambient.example/")
    assert resolve_antigravity_credentials().environment() == {
        "GEMINI_API_KEY": "configured-key",
        "GOOGLE_GEMINI_BASE_URL": "https://gateway.example/gemini",
    }


def test_missing_selected_secret_never_falls_back_to_ambient_or_oauth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    save_provider(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "ambient-key")
    monkeypatch.setattr("omnigent.onboarding.gemini_auth.gemini_login_detected", lambda: True)
    assert not antigravity_credentials_ready()
    with pytest.raises(OmnigentError):
        launch_env()


@pytest.mark.parametrize(
    "harness", ["antigravity-native", "native-antigravity", "agy-native", "native-agy"]
)
def test_host_setup_hint_preserves_saved_credential_error(tmp_path, harness):
    from omnigent.onboarding.harness_install import harness_setup_hint

    save_provider(tmp_path)
    hint = harness_setup_hint(harness)
    assert "no stored secret" in hint
    assert "Run omni setup on the host" in hint
    assert "install.sh" not in hint


def test_env_reference_resolved_at_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    save_provider(tmp_path, ref="env:CORPORATE_GEMINI_KEY")
    monkeypatch.setenv("CORPORATE_GEMINI_KEY", "rotated-fake-key")
    assert resolve_antigravity_credentials().api_key == "rotated-fake-key"


def test_legacy_listing_url_is_not_used_for_native_requests(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "gemini": {
                        "kind": "key",
                        "default": True,
                        "gemini": {
                            "base_url": GEMINI_API_BASE_URL + "/v1beta/openai",
                            "api_key": "fake",
                        },
                    }
                }
            }
        )
    )
    assert resolve_antigravity_credentials().base_url == GEMINI_API_BASE_URL


def test_legacy_setup_key_is_usable_by_native_agy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "ambient-fake")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://ambient.example/gemini")
    secrets.store_secret("antigravity", "legacy-fake")
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"antigravity": {"api_key_ref": "keychain:antigravity"}})
    )
    credentials = resolve_antigravity_credentials()
    assert credentials.api_key == "legacy-fake"
    assert credentials.base_url == GEMINI_API_BASE_URL


@pytest.mark.parametrize("prefix", ["", "OMNIGENT_"])
def test_ambient_gateway(monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    monkeypatch.setenv(prefix + "GEMINI_API_KEY", "ambient-fake")
    monkeypatch.setenv(prefix + "GOOGLE_GEMINI_BASE_URL", "https://ambient.example/gemini/")
    assert resolve_antigravity_credentials().base_url == "https://ambient.example/gemini"


def test_oauth_fallback_keeps_the_users_agy_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("omnigent.onboarding.gemini_auth.gemini_login_detected", lambda: True)
    assert antigravity_credentials_ready()
    assert resolve_antigravity_credentials() is None
    env = launch_env()
    assert credential_env(env) == {}
    assert "HARNESS_ACP_AUTH_METHOD" not in env
    assert "--gemini_dir" not in env["HARNESS_ACP_COMMAND"]


@pytest.mark.parametrize(
    "url",
    [
        "https://gateway.example/v1beta",
        "https://gateway.example/v1beta/openai/",
        "https://gateway.example/openai/",
        "https://gateway.example/v1beta/models/gemini:generateContent",
        "https://user:secret@gateway.example",
        "https://gateway.example/?key=secret",
        "file:///tmp/gateway",
        "https://gateway.example:invalid",
    ],
)
def test_invalid_gateway_url_is_actionable_and_does_not_echo_secrets(url: str) -> None:
    with pytest.raises(OmnigentError) as exc:
        validate_gemini_base_url(url)
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize(
    "url",
    [
        "https://workspace.cloud.databricks.com/",
        "https://workspace.azuredatabricks.net/ai-gateway/gemini",
        "https://workspace.gcp.databricks.com/ai-gateway/mlflow/v1/responses",
        "https://gateway.example/v1/responses",
        "https://gateway.example/v1/chat/completions",
        "https://api.openai.com/v1",
        "https://API.OPENAI.COM./v1",
    ],
)
def test_incompatible_saved_gateway_blocks_launch_without_ambient_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str
) -> None:
    entry = {
        "kind": "gateway",
        "default": ["gemini"],
        "gemini": {"base_url": url, "api_key_ref": "keychain:gateway"},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"providers": {"gateway": entry}}))
    secrets.store_secret("gateway", "configured-key")
    monkeypatch.setenv("GEMINI_API_KEY", "ambient-key")
    with pytest.raises(OmnigentError):
        launch_env()
    assert not antigravity_credentials_ready()


@pytest.mark.parametrize("url", ["https://gateway.example/v1", "https://openai.com.example/v1"])
def test_custom_gemini_root_can_use_v1(url: str) -> None:
    assert validate_gemini_base_url(url) == url


@pytest.mark.parametrize("kind", ["gateway", "local"])
@pytest.mark.parametrize("compatible", [True, False])
@pytest.mark.parametrize("legacy_key", [False, True], ids=["oauth", "legacy-key"])
def test_upgrade_of_existing_gemini_block_preserves_other_defaults(
    monkeypatch, tmp_path, kind, compatible, legacy_key
):
    from omnigent.onboarding.provider_config import (
        default_provider_for_harness,
        set_default_provider,
    )

    config = {
        "providers": {
            "existing": {
                "kind": kind,
                "default": True,
                "openai": {"base_url": "https://gateway.example/v1", "api_key": "openai-fake"},
                "gemini": {
                    "base_url": "https://gateway.example/gemini"
                    if compatible
                    else "https://gateway.example/v1/responses",
                    "api_key": "gemini-fake",
                },
            }
        }
    }
    if legacy_key:
        secrets.store_secret("legacy", "legacy-key")
        config["antigravity"] = {"api_key_ref": "keychain:legacy"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    before = path.read_bytes()
    monkeypatch.setattr("omnigent.onboarding.gemini_auth.gemini_login_detected", lambda: True)
    assert default_provider_for_harness(config, "native-codex").name == "existing"
    assert default_provider_for_harness(config, "antigravity-native") is None
    assert antigravity_credentials_ready()
    expected_env = (
        {"GEMINI_API_KEY": "legacy-key", "GOOGLE_GEMINI_BASE_URL": GEMINI_API_BASE_URL}
        if legacy_key
        else {}
    )
    assert credential_env(launch_env()) == expected_env
    assert path.read_bytes() == before

    # Selecting Gemini explicitly activates the gateway without disturbing Codex.
    config["providers"] = set_default_provider(config["providers"], "existing", "gemini")
    path.write_text(yaml.safe_dump(config))
    before = path.read_bytes()
    if compatible:
        assert launch_env()["GOOGLE_GEMINI_BASE_URL"] == "https://gateway.example/gemini"
    else:
        with pytest.raises(OmnigentError, match="OpenAI Responses"):
            launch_env()
    assert path.read_bytes() == before
    # Remove only Gemini's default to recover OAuth without changing Codex routing.
    config["providers"]["existing"]["default"] = ["openai"]
    path.write_text(yaml.safe_dump(config))
    assert credential_env(launch_env()) == expected_env
    assert default_provider_for_harness(config, "native-codex").name == "existing"


@pytest.mark.parametrize(
    "profile_text",
    [
        "token = private-malformed-secret\n",
        "[broken]\nhost = https://workspace.example\nprivate-malformed-secret\n",
        "[broken]\nhost = https://one.example\nhost = https://two.example\n",
    ],
)
def test_launch_and_readiness_handle_malformed_databricks_profile(
    monkeypatch, tmp_path, profile_text
):
    profile = tmp_path / "databrickscfg"
    profile.write_text(profile_text)
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(profile))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "broken": {
                        "kind": "databricks",
                        "profile": "broken",
                        "native_gemini": True,
                        "default": ["gemini"],
                    }
                }
            }
        )
    )
    with pytest.raises(OmnigentError) as excinfo:
        launch_env()
    assert excinfo.value.code == ErrorCode.HARNESS_NOT_CONFIGURED
    assert "Repair" in excinfo.value.message
    assert "profile" in excinfo.value.message
    assert "private-malformed-secret" not in excinfo.value.message
    assert not antigravity_credentials_ready()


@pytest.mark.parametrize(
    "error",
    [
        OmnigentError("private-error-marker", code=ErrorCode.INTERNAL_ERROR),
        OSError("private-error-marker"),
        ValueError("private-error-marker"),
    ],
)
def test_host_setup_hint_falls_back_for_unexpected_credential_error(monkeypatch, error):
    from omnigent.onboarding.harness_install import harness_setup_hint

    def fail():
        raise error

    monkeypatch.setattr(
        "omnigent.harnesses.antigravity_native.credentials.resolve_antigravity_credentials", fail
    )
    hint = harness_setup_hint("antigravity-native")
    assert "private-error-marker" not in hint
    assert "install" in hint
