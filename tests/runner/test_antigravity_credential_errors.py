"""Saved Gemini credential errors through the runner's antigravity-native spawn env."""

import pytest
import yaml

from omnigent.errors import ErrorCode, OmnigentError
from omnigent.runner.app import _build_spawn_env_from_spec
from omnigent.spec.types import AgentSpec, ExecutorSpec


@pytest.mark.parametrize("failure", ["missing-secret", "incompatible-url", "malformed-profile"])
def test_saved_credentials_reach_runner_spawn_error(monkeypatch, tmp_path, failure):
    monkeypatch.setenv("OMNIGENT_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("OMNIGENT_DISABLE_KEYRING", "1")
    monkeypatch.setattr(
        "omnigent.harnesses.antigravity_native.spawn_env.agy_binary_path", lambda: "/unused/agy"
    )
    entry = {
        "kind": "gateway",
        "default": ["gemini"],
        "gemini": {
            "base_url": "https://gateway.example/gemini",
            "api_key_ref": "keychain:missing",
        },
    }
    expected = "setup"
    if failure == "incompatible-url":
        entry["gemini"] = {"base_url": "https://api.openai.com/v1", "api_key": "fake"}
        expected = "OpenAI Responses"
    if failure == "malformed-profile":
        entry = {
            "kind": "databricks",
            "profile": "broken",
            "native_gemini": True,
            "default": ["gemini"],
        }
        profile = tmp_path / "databrickscfg"
        profile.write_text("token = private-malformed-secret\n")
        monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(profile))
        expected = "Repair"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"providers": {"selected": entry}}))
    spec = AgentSpec(
        spec_version=1,
        name="credential-test",
        instructions="Test agent.",
        executor=ExecutorSpec(type="omnigent", config={"harness": "antigravity-native"}),
    )

    with pytest.raises(OmnigentError) as excinfo:
        _build_spawn_env_from_spec(spec, "antigravity-native", cwd=tmp_path)

    assert excinfo.value.code == ErrorCode.HARNESS_NOT_CONFIGURED
    assert expected in excinfo.value.message
    assert "private-malformed-secret" not in excinfo.value.message
