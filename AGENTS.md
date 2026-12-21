# AGENTS.md

Guide for coding agents working on this repo.

## What this is

A single-file Open WebUI Filter Function (`owui_reasoning_controls.py`) that injects provider-appropriate reasoning-effort and thinking on/off parameters into OpenAI-compatible chat completion requests. Targets **Open WebUI 0.13+**, where valves live in the model-controls menu. Installed by pasting/importing the file into Admin → Functions; there is no package and no runtime dependency beyond the Python standard library and pydantic (provided by Open WebUI).

## Layout

- `owui_reasoning_controls.py` — the entire plugin: provider table, shaping functions, `Filter`, and a `__main__` smoke test.
- `test_reasoning_controls.py` — unittest tests (provider detection, request shaping, inlet behavior).
- `Makefile` — `install`, `test`, `smoke`, `check`.
- `.github/workflows/tests.yml` — CI.
- `README.md`, `LICENSE`, `AGENTS.md` — user docs, MIT license, this guide.

## Setup and commands

```bash
python3 -m venv .venv && . .venv/bin/activate
make install
make check
```

`make check` runs the smoke test (`python owui_reasoning_controls.py`) then the unittest suite. `make test` and `make smoke` run them separately. CI (`.github/workflows/tests.yml`) runs `make install` then `make check` on Python 3.11 and 3.12 for every pull request. Do not hardcode test counts in docs or comments.

Run a subset with unittest's dotted names:

```bash
python -m unittest -v test_reasoning_controls.InletTest
python -m unittest test_reasoning_controls.ProviderDetectionTest.test_hosts
```

## Architecture

- `Filter` has nested `Valves` (admin: `debug`) and `UserValves` (per-user: `enable_model_variant_override` master switch, `thinking_variant` effort dropdown, `toggle_thinking` tri-state `default|on|off`).
- `inlet()` reads `__user__["valves"]`, returns the body untouched if valves are missing, the master switch is off, or both controls are `default`. It also leaves the body untouched for a `generic` provider on a model that is not OpenAI-compatible (`urlIdx` absent and `owned_by != "openai"`). It then resolves the provider and applies effort first, thinking last (thinking wins on shared keys), and "thinking on" suppresses an effort of `none`.
- Provider detection order (`_provider_for`): base URL first (`__model__["base_url"]`, else `urlIdx`; a preset without `urlIdx` is resolved through its `info.base_model_id` via `request.app.state.MODELS`), then the model-id prefix (body `model`, `__model__["id"]`, then `base_model_id`), else `generic`.
- Host matching: `hosts` matches exactly or as a subdomain; `host_suffixes` covers dash-prefixed regional hosts such as `us-central1-aiplatform.googleapis.com` (Vertex); `host_prefixes` covers service-prefixed hosts such as `bedrock-runtime.<region>` (Bedrock). Entries are scanned in `PROVIDERS` insertion order and the first match wins.

## PROVIDERS table and shaping

Each `PROVIDERS` entry has `hosts`/`aliases` (which decide applicability) and `effort`/`thinking` callables (what goes into the body). `*_EFFORT_OVERRIDES` maps are partial alias maps applied with `.get(value, value)`.

Family guards read the model from the body via `_upstream_name(body)` (lowercased, vendor prefix stripped) and exist to avoid guaranteed 400s from upstream APIs: Kimi effort only on K3, MiniMax forced-thinking models, z.ai GLM-5.3/5.4 effort clamps and skipped "off" (also GLM-4.7), and the `BEDROCK_FAMILIES` table (per-family accepted levels plus on/off floors). Treat these as correctness constraints, not decoration.

## Rules for changes

- Keep it a single file: Open WebUI loads one source. No modules, no package.
- Standard library + pydantic only. Do not add dependencies.
- Adding a provider: one `PROVIDERS` entry, a host case in `ProviderDetectionTest.test_hosts`, and a shape test. Update the provider table in `README.md`.
- Never emit `reasoning_effort: "none"` to forced-thinking families (or any spelling a family rejects); omit the key instead.
- Run `make check` before finishing.

## Testing notes

Tests import the plugin directly (same directory, no package), need `pydantic>=2` (v2 only: tests use `model_fields` and annotation introspection), and use `unittest`. A new provider is automatically covered by `test_every_provider_with_a_host_matches_it`, `test_hosts_are_unique`, `test_every_provider_shapes_a_body`, `test_inlet_works_for_every_provider` and `test_inlet_is_idempotent`; add a specific shape test when its behavior differs. The plugin also has a `__main__` smoke test with assertions; keep it passing when you change shaping behavior.
