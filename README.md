# Open WebUI Thinking Reasoning Controls

An Open WebUI **Filter Function** that adds reasoning-effort and thinking controls to OpenAI-compatible connections. One plugin, many providers.

![Reasoning Controls user valves in Open WebUI: Enable Model Variant Override on, Thinking Variant max, Toggle Thinking on](assets/screenshot.png)

*Per-user valves under Controls → Valves in the chat.*

Requires **Open WebUI 0.13 or newer** (valves moved into the model-controls menu in 0.13).

## Prerequisites

- Open WebUI 0.13+ with admin access (Functions are admin-only).
- At least one OpenAI-compatible connection configured. This filter shapes requests; it does not add providers.
- For non-admins: **Allow Chat Controls** and **Allow Chat Valves** in the user or group permissions.
- For development: Python 3.11+.

## Files

| File | Purpose |
|---|---|
| `owui_reasoning_controls.py` | The filter function to paste/import into Open WebUI |
| `test_reasoning_controls.py` | Unit tests (provider detection, request shaping, inlet behavior) |
| `Makefile` | `install`, `test`, `smoke`, `check` |
| `.github/workflows/tests.yml` | Runs `make check` on every pull request |
| `AGENTS.md` | Guide for coding agents working on this repo |
| `LICENSE` | MIT license |
| `assets/screenshot.png` | Screenshot used above |

## Install

1. Open WebUI → **Admin → Functions → + → New Function** (or Import).
2. Give it a name such as `Reasoning Controls` (and an ID such as `reasoning_controls` if asked), paste `owui_reasoning_controls.py`, and **Save**.
3. Enable it.
4. Recommended: function menu (⋯) → **Global** on. It then runs in every chat with no per-conversation clicking. Without Global, attach it to specific models in the model editor's **Filters** section.
5. In a chat: knobs/Controls menu → **Valves** → set your controls.

The function's admin valves (gear icon on the function row) only contain a `debug` switch. The effort/thinking controls are **per-user valves**, reached from the chat's **Controls → Valves** panel.

## User valves

| Valve | Meaning |
|---|---|
| Enable model variant override | Master switch. Off = the filter changes nothing. |
| Thinking variant | Effort to send: `default`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. |
| Toggle thinking | `default`, `on` or `off`. Applied after effort, so it wins on conflicts. |

`default` means "send nothing and keep the model's own default". A boolean toggle cannot express that third state, which is why Toggle thinking is a three-value dropdown.

## Warnings

- **"Off" is not always off.** Some models force thinking: the request may be a no-op, clamp to the lowest level, or return a 400. Groq GPT-OSS "off" only hides the reasoning trace; the tokens are still generated and billed.
- **Effort values are a global dropdown, not per model.** A provider may reject a value that another model accepts. The chat shows the provider's error.
- **Global applies to every chat.** Use per-model Filters if you want the controls only on some models.
- **Silent no-op:** without the valves permission, or if saved valve values no longer validate, the filter runs but changes nothing.

## Provider shapes

Provider is detected from the connection base URL first, then the model-id prefix (including a preset's `base_model_id`).

| Provider | Effort | Thinking on / off |
|---|---|---|
| OpenRouter, Kilo | `reasoning.effort` | `reasoning.enabled` |
| NanoGPT | `reasoning_effort` | `reasoning.enabled` / `reasoning_effort: none` |
| DeepSeek | `reasoning_effort` | `thinking.type` |
| z.ai / Zhipu | `reasoning_effort` | `thinking.type` |
| Alibaba / Qwen | `reasoning_effort` | `enable_thinking` |
| Ollama Cloud | `reasoning_effort` | `reasoning_effort: high` / `none` |
| CommandCode | `reasoning_effort` (`none`→`off`) | `reasoning_effort: off` |
| NVIDIA NIM | `reasoning_effort` | `chat_template_kwargs.enable_thinking` |
| Mistral | `reasoning_effort` | off → `reasoning_effort: none` |
| Muse (Meta) | `reasoning_effort` | no off switch; clamps to `minimal` |
| Kimi / Moonshot | `reasoning_effort` (K3 only) | `thinking.type` (K2.6 only; K3/K2.7-code forced) |
| Tencent / Hunyuan | `reasoning_effort` | `thinking.type` |
| Groq | `reasoning_effort` | Qwen: `none`; GPT-OSS: hide trace only |
| Azure Foundry | `reasoning_effort` (flat only) | off → `reasoning_effort: none` |
| Hugging Face | `reasoning_effort` | off → `reasoning_effort: none` |
| MiniMax | `reasoning_effort` (M4/M3.1) | `thinking.type` (M3 only) |
| Vercel AI Gateway | `reasoning_effort` | `reasoning.enabled` |
| Perplexity | `reasoning_effort` (Sonar narrowed) | off → `none` (Orchestrator only) |
| Vertex AI | `reasoning_effort` (Gemini/GPT-OSS) | `thinking_config` / `enable_thinking` |
| DeepInfra | `reasoning_effort` | off → `reasoning_effort: none` |
| Amazon Bedrock | `reasoning_effort` per family | family-specific floor |
| OpenCode Zen | `reasoning_effort` | off → `reasoning_effort: none` |
| Grok / xAI | `reasoning_effort` | off → `none` (only grok-4.3) |
| OpenAI | `reasoning_effort` | off → `reasoning_effort: none` |
| Gemini | `reasoning_effort` | off → `reasoning_effort: none` |
| Anthropic | `reasoning_effort` | not injected |
| Anything else | `reasoning_effort` | off → `reasoning_effort: none` |

Special handling: z.ai GLM-5.3/5.4 effort is clamped to `low`/`high`/`max`, and `none` is mapped to `low` on forced-thinking GLM families (5.3, 5.4, 4.7). DeepSeek aliases (`minimal→low`, `medium/xhigh→high`) are applied. Bedrock uses a per-family table; Claude and Nova are skipped because they are not served on Chat Completions.

## Persistence

`UserValves` are stored per user in the database, so they survive switching conversations and resuming old ones. They are **per user, not per chat**: one set of values is shared by every conversation. Open WebUI has no per-chat valve storage.

## Adding a provider

Add one entry to `PROVIDERS` in the script:

```python
"my-provider": {
    "hosts": ("api.example.com",),
    "aliases": ("my-provider",),
    "effort": _effort_flat,
    "thinking": _thinking_flat,
},
```

`hosts` are matched exactly or as a subdomain. Use `host_suffixes` for dash-prefixed regional hosts and `host_prefixes` for service-prefixed hosts.

## Development

```bash
python3 -m venv .venv && . .venv/bin/activate
make install      # pydantic>=2,<3
make check        # smoke test + unit tests
make test         # unit tests only
make smoke        # smoke test only
```

Or run them directly (both need `pydantic>=2`):

```bash
python3 owui_reasoning_controls.py   # built-in smoke test
python3 -m unittest -v              # unit tests, from the repo root
```

CI runs the same `make check` on Python 3.11 and 3.12 for every pull request.

## License

MIT © 2026 Arda Kilicdagi. See [LICENSE](LICENSE).
