# Antigravity-native adapter tests

Tests here mirror `omnigent/harnesses/antigravity_native/`. Runner, runtime and full
CLI/browser journeys stay in their owning suites. See [the placement guide](../../README.md).

The harness runs the user-installed `agy` binary over its ACP server (`agy acp`)
through the generic ACP wrap, so only the agy-specific pieces are tested here:
credential resolution into the spawn env (`test_antigravity_native_credentials.py`)
and the Databricks Gemini gateway (`test_antigravity_native_gateway.py`). The
spawn-env mode matrix lives in `tests/runtime/test_antigravity_native_spawn_env.py`
and the ACP transport in `tests/inner/test_acp_executor.py`.

Run this adapter family with retries disabled:

```sh
uv run --no-sync pytest tests/harnesses/antigravity_native --reruns 0 -n 4 --dist loadfile
```
