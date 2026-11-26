"""Structural guard for the debby-agy example bundle (examples/debby-agy).

debby-agy is stock Debby (examples/debby) plus a Gemini head, with the brain
moved onto the Antigravity SDK harness: three plain responders — ``claude``
(claude-sdk), ``gpt`` (codex), ``gemini`` (antigravity) — fanned out on every
question, plus a 3-way ``debate`` skill. The brain and the gemini head are
deliberately unpinned: a hardcoded model id fails the repo's
no-hardcoded-models hook, so the model is pinned at run time through the
``HARNESS_ANTIGRAVITY_MODEL`` env var documented in the bundle's header
(the run instructions cover forwarding it with
``OMNIGENT_SESSION_ENV_PASSTHROUGH``).

This is a non-live parse-only check so it runs in the default suite (the
dir-shaped example's own e2e coverage lives under ``tests/e2e``, which is
ignored by default). Mirrors ``tests/spec/test_debby_example.py``.
"""

from __future__ import annotations

from pathlib import Path

from omnigent.spec import load
from omnigent.spec.types import AgentSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEBBY_AGY_DIR = _REPO_ROOT / "examples" / "debby-agy"

# The env var that pins every antigravity executor in a run, and the passthrough
# var that forwards it from the launching shell to the session's runner. Both
# are asserted against the bundle's documented run instructions so a doc edit
# that drops the pin recipe (or the forwarding step that makes it reachable)
# fails here rather than silently shipping an example whose model pin never
# takes effect.
_ANTIGRAVITY_MODEL_ENV = "HARNESS_ANTIGRAVITY_MODEL"
_SESSION_PASSTHROUGH_ENV = "OMNIGENT_SESSION_ENV_PASSTHROUGH"


def _load_spec() -> AgentSpec:
    return load(_DEBBY_AGY_DIR)


def test_brain_runs_on_antigravity() -> None:
    """The brain orchestrates on the antigravity harness, unpinned.

    The example's whole point is a Neon-on-Antigravity brain: if the brain
    drifts back to claude-sdk (the stock Debby layout), it stops exercising
    the antigravity harness on the orchestration path. A pinned brain model
    would fail the no-hardcoded-models hook, so the pin belongs in the
    documented env var instead.
    """
    spec = _load_spec()
    assert spec.name == "debby-agy"
    assert spec.executor.harness_kind == "antigravity", (
        "debby-agy's brain must run on the 'antigravity' harness; got "
        f"{spec.executor.harness_kind!r}."
    )
    assert spec.executor.model is None, (
        "debby-agy's brain must not pin a model in YAML — the "
        f"{_ANTIGRAVITY_MODEL_ENV} env var (documented in the bundle header) "
        "is the pin path, and a hardcoded id fails the no-hardcoded-models hook."
    )


def test_three_heads_on_three_harnesses() -> None:
    """Exactly three heads — claude on claude-sdk, gpt on codex, gemini on
    antigravity — so every answer contrasts three distinct vendors.

    A missing/renamed head, or two heads landing on the same harness, removes
    the cross-model contrast that is debby-agy's entire reason to exist. The
    gpt head stays on codex (not openai-agents) for the same reason as stock
    Debby: the openai-agents harness treats an unpinned model as a Databricks
    model and silently falls back to ambient Databricks credentials.
    """
    spec = _load_spec()
    by_name = {a.name: a for a in spec.sub_agents}
    assert sorted(by_name) == ["claude", "gemini", "gpt"], (
        f"debby-agy should declare exactly the claude/gemini/gpt heads; got {sorted(by_name)}."
    )
    fam = {a.name: a.executor.config.get("harness") for a in spec.sub_agents}
    assert fam["claude"] == "claude-sdk"
    assert fam["gpt"] == "codex"
    assert fam["gemini"] == "antigravity"
    # Three distinct harnesses → the heads always disagree across vendors.
    assert len(set(fam.values())) == 3
    assert sorted(spec.tools.agents) == ["claude", "gemini", "gpt"]


def test_heads_are_unpinned() -> None:
    """No head pins a model, a profile, or auth in YAML.

    Un-pinning is load-bearing: claude/gpt inherit whatever provider the user
    configured (an Anthropic / OpenAI key, subscription, or gateway), and the
    gemini head's model comes from the documented env var. A YAML pin would
    also fail the no-hardcoded-models hook.
    """
    spec = _load_spec()
    for head in spec.sub_agents:
        assert head.executor.model is None, head.name
        assert head.executor.profile is None, head.name
        assert head.executor.auth is None, head.name


def test_debate_skill_present() -> None:
    """The 3-way ``debate`` skill is discovered from skills/debate/SKILL.md."""
    spec = _load_spec()
    assert sorted(s.name for s in spec.skills) == ["debate"]
    skill_md = (_DEBBY_AGY_DIR / "skills" / "debate" / "SKILL.md").read_text(encoding="utf-8")
    # The 3-way labels the prompt and the skill share; a two-way regression
    # (one partner missing from the critique round) loses a voice per round.
    for label in ("🟠 Claude", "🔵 GPT", "🔴 Gemini"):
        assert label in skill_md, f"the debate skill must keep the {label!r} section."


def test_model_pin_documented_in_header() -> None:
    """The header documents the env-var model pin and its forwarding.

    ``HARNESS_ANTIGRAVITY_MODEL`` pins every antigravity executor in the run
    (brain + gemini head) but only reaches the runner when the launching shell
    lists it in ``OMNIGENT_SESSION_ENV_PASSTHROUGH`` — the host daemon starts
    from an allowlisted environment, so a bare export does not propagate.
    Dropping either half of that recipe from the docs leaves users on the SDK
    default model with no hint why.
    """
    header = (_DEBBY_AGY_DIR / "config.yaml").read_text(encoding="utf-8")
    assert _ANTIGRAVITY_MODEL_ENV in header
    assert _SESSION_PASSTHROUGH_ENV in header
    for head_dir in ("claude", "gpt", "gemini"):
        head_yaml = (_DEBBY_AGY_DIR / "agents" / head_dir / "config.yaml").read_text(
            encoding="utf-8"
        )
        assert "model:" not in head_yaml, f"the {head_dir} head must stay unpinned"


def test_os_env_and_async_match_stock_debby() -> None:
    """The orchestration surface matches stock Debby: async + cancellable,
    ``os_env`` with an unsandboxed caller-process shell, and the same
    blast-radius guardrail on every spec.

    Dropping ``os_env`` would leave the brain with no file/shell tools; losing
    ``async: true`` would break the fan-out (the heads answer through the
    inbox after the brain's turn ends). ``cancellable`` is a YAML-only flag
    (not an ``AgentSpec`` field), so it is asserted against the config text.
    """
    spec = _load_spec()
    assert spec.async_enabled is True
    assert spec.os_env is not None
    assert spec.os_env.type == "caller_process"
    assert spec.os_env.sandbox is not None
    assert spec.os_env.sandbox.type == "none"
    policy_names = {p.name for p in (spec.guardrails.policies or [])}
    assert "blast_radius" in policy_names, (
        "the brain must keep the blast-radius guardrail Polly and Debby use."
    )
    config_text = (_DEBBY_AGY_DIR / "config.yaml").read_text(encoding="utf-8")
    assert "async: true" in config_text
    assert "cancellable: true" in config_text
