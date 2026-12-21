"""
title: Reasoning Controls
author: Arda Kilicdagi
version: 0.1.0
required_open_webui_version: 0.13.0
description: Provider-aware reasoning effort and thinking toggle for OpenAI-compatible connections.
"""

import logging
from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

# DeepSeek documents these aliases (reasoning_effort enum is none/low/high/max).
DEEPSEEK_EFFORT_OVERRIDES = {
    "minimal": "low",
    "medium": "high",
    "xhigh": "high",
}

# GLM-5.3/5.4 accept only low/high/max and force thinking; GLM-4.7 also forces it.
ZAI_FORCED_THINKING = ("glm-5.3", "glm-5.4", "glm-4.7")
ZAI_EFFORT_OVERRIDES = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


# ---------------------------------------------------------------------------
# Request shaping
# ---------------------------------------------------------------------------


def _set_reasoning(body: dict, effort: Optional[str] = None, enabled: Optional[bool] = None) -> None:
    existing = body.get("reasoning")
    reasoning = dict(existing) if isinstance(existing, dict) else {}
    if effort is not None:
        reasoning["effort"] = effort
    if enabled is not None:
        reasoning["enabled"] = enabled
    body["reasoning"] = reasoning


def _effort_reasoning(body: dict, value: str) -> None:
    _set_reasoning(body, effort=value)


def _thinking_reasoning(body: dict, enabled: bool) -> None:
    _set_reasoning(body, enabled=enabled)


def _effort_flat(body: dict, value: str) -> None:
    body["reasoning_effort"] = value


def _thinking_type(body: dict, enabled: bool) -> None:
    body["thinking"] = {"type": "enabled" if enabled else "disabled"}


def _effort_deepseek(body: dict, value: str) -> None:
    body["reasoning_effort"] = DEEPSEEK_EFFORT_OVERRIDES.get(value, value)


def _effort_zai(body: dict, value: str) -> None:
    model = str(body.get("model") or "").lower()
    if value == "none" and any(name in model for name in ZAI_FORCED_THINKING):
        value = "low"  # forced thinking rejects "none"
    if any(name in model for name in ("glm-5.3", "glm-5.4")):
        value = ZAI_EFFORT_OVERRIDES.get(value, value)
    body["reasoning_effort"] = value


def _thinking_zai(body: dict, enabled: bool) -> None:
    model = str(body.get("model") or "").lower()
    if not enabled and any(name in model for name in ZAI_FORCED_THINKING):
        return  # forced thinking: injecting "disabled" is a 400
    body["thinking"] = {"type": "enabled" if enabled else "disabled"}


def _thinking_flat(body: dict, enabled: bool) -> None:
    # Only the "off" side has a portable spelling; "on" means send nothing.
    if not enabled:
        body["reasoning_effort"] = "none"


def _thinking_nanogpt(body: dict, enabled: bool) -> None:
    if enabled:
        _set_reasoning(body, enabled=True)
    else:
        body["reasoning_effort"] = "none"


COMMANDCODE_EFFORT_OVERRIDES = {"none": "off", "minimal": "low"}
KIMI_EFFORT_OVERRIDES = {"minimal": "low", "medium": "high"}
TENCENT_EFFORT_OVERRIDES = {"minimal": "low", "medium": "high", "xhigh": "high", "max": "high"}


def _upstream_name(body: dict) -> str:
    return str(body.get("model") or "").lower().rsplit("/", 1)[-1]


def _effort_kimi(body: dict, value: str) -> None:
    # Only the K3 family exposes reasoning_effort; K2.x rejects or ignores it.
    if "k3" not in _upstream_name(body):
        return
    body["reasoning_effort"] = KIMI_EFFORT_OVERRIDES.get(value, value)


def _thinking_kimi(body: dict, enabled: bool) -> None:
    model = _upstream_name(body)
    if "k3" in model or "k2.7-code" in model:
        return  # forced thinking; "disabled" errors
    body["thinking"] = {"type": "enabled" if enabled else "disabled"}


def _effort_tencent(body: dict, value: str) -> None:
    # Hunyuan folds unknown levels internally; map to its documented set.
    body["reasoning_effort"] = TENCENT_EFFORT_OVERRIDES.get(value, value)


def _effort_groq(body: dict, value: str) -> None:
    model = _upstream_name(body)
    if model.startswith("gpt-oss") and value not in ("low", "medium", "high"):
        value = "high" if value in ("xhigh", "max") else "medium"
    elif model.startswith("qwen") and value not in ("none", "default", "low", "medium", "high"):
        value = "high" if value in ("xhigh", "max") else "default"
    body["reasoning_effort"] = value


MINIMAX_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _effort_minimax(body: dict, value: str) -> None:
    model = _upstream_name(body)
    # M2 has no dial; M3 ignores effort; "none" is a 400 on MiniMax-branded models.
    if model.startswith(("minimax-m2", "minimax-m3")) and not model.startswith("minimax-m3.1"):
        return
    if value in MINIMAX_EFFORTS:
        body["reasoning_effort"] = value


def _thinking_minimax(body: dict, enabled: bool) -> None:
    model = _upstream_name(body)
    if model.startswith(("minimax-m2", "minimax-m4", "minimax-m3.1")):
        return  # forced thinking; "disabled" returns 400
    body["thinking"] = {"type": "adaptive" if enabled else "disabled"}


LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
BEDROCK_PROFILES = {"us", "eu", "au", "in", "jp", "ca", "us-gov", "global"}

# prefix -> (accepted levels, level for thinking ON, level for thinking OFF)
# Claude and Nova are not served on Chat Completions, so they have no entry.
BEDROCK_FAMILIES = (
    ("openai.gpt-oss", ("low", "medium", "high"), "medium", "low"),
    ("openai.gpt-5", ("none", "low", "medium", "high", "xhigh"), "medium", "none"),
    ("openai.gpt-6.1-sol", ("low", "medium", "high", "xhigh", "max"), "medium", "low"),
    ("openai.gpt-6.2-sol", ("low", "medium", "high", "xhigh", "max"), "medium", "low"),
    ("openai.gpt-6-astra", ("low", "medium", "high", "xhigh", "max"), "medium", "low"),
    ("openai.gpt-6.2-astra", ("low", "medium", "high", "xhigh", "max"), "medium", "low"),
    ("openai.gpt-6", ("none", "low", "medium", "high", "xhigh", "max"), "medium", "none"),
    ("zai.glm-5.4", ("low", "high", "max"), "high", "low"),
    ("zai.glm-5.3", ("low", "medium", "high", "xhigh", "max"), "high", "low"),
    ("zai.glm", ("none", "low", "medium", "high"), "high", "none"),
    ("moonshotai.kimi-k3", ("none", "low", "medium", "high", "xhigh", "max"), "high", "none"),
    ("moonshot", ("none", "low", "medium", "high"), "high", "none"),
    ("qwen.", ("none", "low", "medium", "high"), "high", "none"),
    ("deepseek.", ("none", "low", "medium", "high"), "high", "none"),
    ("minimax.", ("none", "low", "medium", "high"), "high", "none"),
    ("nvidia.", ("none", "low", "medium", "high"), "high", "none"),
    ("xai.grok-4.6", ("low", "medium", "high", "xhigh"), "high", "low"),
    ("xai.grok-4.7", ("low", "medium", "high", "xhigh"), "high", "low"),
    ("xai.grok", ("none", "low", "medium", "high", "xhigh"), "medium", "none"),
    ("google.gemma-4", ("none", "high"), "high", "none"),
    ("mistral.magistral", ("none", "low", "medium", "high"), "high", "none"),
    ("amazon.ergo", ("low", "medium", "high", "xhigh", "max"), "medium", "low"),
)


def _bedrock_family(model: str):
    head, _, rest = model.partition(".")
    if head in BEDROCK_PROFILES:
        model = rest
    for prefix, levels, on, off in BEDROCK_FAMILIES:
        if model.startswith(prefix):
            return levels, on, off
    return None


def _clamp_effort(value: str, levels: tuple) -> str:
    if value not in LEVELS:
        return "medium"
    allowed = [v for v in levels if LEVELS.index(v) <= LEVELS.index(value)]
    return allowed[-1] if allowed else levels[0]


def _effort_bedrock(body: dict, value: str) -> None:
    family = _bedrock_family(_upstream_name(body))
    if not family:
        return  # unsupported family: send nothing rather than a 400
    value = "low" if value == "minimal" else value  # minimal is refused everywhere
    body["reasoning_effort"] = _clamp_effort(value, family[0])


def _enable_reasoning(body: dict, default: str) -> None:
    """Turn thinking on, replacing a leftover off value but keeping a real level."""
    if body.get("reasoning_effort") in (None, "none", "off"):
        body["reasoning_effort"] = default


def _thinking_bedrock(body: dict, enabled: bool) -> None:
    family = _bedrock_family(_upstream_name(body))
    if not family:
        return
    if enabled:
        _enable_reasoning(body, family[1])
    else:
        body["reasoning_effort"] = family[2]


def _effort_vertex(body: dict, value: str) -> None:
    model = _upstream_name(body)
    if model.startswith(("gemini", "gpt-oss")):
        body["reasoning_effort"] = value
    elif model.startswith(("glm", "gemma")):
        kwargs = dict(body.get("chat_template_kwargs") or {})
        kwargs["enable_thinking"] = value != "none"
        body["chat_template_kwargs"] = kwargs


def _thinking_vertex(body: dict, enabled: bool) -> None:
    model = _upstream_name(body)
    if model.startswith("gemini"):
        # Gemini 3+ cannot disable; MINIMAL is the floor. 2.5 uses a budget.
        if "gemini-2.5" in model:
            # 2.5 Pro cannot disable thinking; -1 is dynamic.
            thinking = {"thinking_budget": -1 if enabled or "pro" in model else 0}
        else:
            # Gemini 3+ cannot disable, and Pro does not support MINIMAL.
            level = "high" if enabled else ("low" if "pro" in model else "minimal")
            thinking = {"thinking_level": level}
        extra = dict(body.get("extra_body") or {})
        google = dict(extra.get("google") or {})
        google["thinking_config"] = thinking
        extra["google"] = google
        body["extra_body"] = extra
        body.pop("reasoning_effort", None)  # the two controls are mutually exclusive
    elif model.startswith(("glm", "gemma")):
        kwargs = dict(body.get("chat_template_kwargs") or {})
        kwargs["enable_thinking"] = enabled
        body["chat_template_kwargs"] = kwargs


SONAR_EFFORT_OVERRIDES = {"none": "minimal", "xhigh": "high", "max": "high"}


def _effort_perplexity(body: dict, value: str) -> None:
    # Legacy Sonar only accepts minimal/low/medium/high.
    if _upstream_name(body).startswith("sonar"):
        value = SONAR_EFFORT_OVERRIDES.get(value, value)
    body["reasoning_effort"] = value


def _thinking_perplexity(body: dict, enabled: bool) -> None:
    # Sonar has no thinking key at all; Orchestrator has no force-on switch.
    if not enabled and not _upstream_name(body).startswith("sonar"):
        body["reasoning_effort"] = "none"


def _thinking_groq(body: dict, enabled: bool) -> None:
    model = _upstream_name(body)
    if model.startswith("qwen"):
        body["reasoning_effort"] = "default" if enabled else "none"
    elif model.startswith("gpt-oss"):
        # No off switch: this only hides the trace, reasoning still runs.
        body["include_reasoning"] = enabled


def _effort_grok(body: dict, value: str) -> None:
    if value == "none" and not _upstream_name(body).startswith("grok-4.3"):
        return  # only grok-4.3 accepts "none"
    body["reasoning_effort"] = value


def _thinking_grok(body: dict, enabled: bool) -> None:
    if not enabled and not _upstream_name(body).startswith("grok-4.3"):
        return  # off maps to "none" on grok-4.3 only
    _thinking_flat(body, enabled)


def _effort_commandcode(body: dict, value: str) -> None:
    # CommandCode rejects none/minimal; off is its only disable spelling.
    body["reasoning_effort"] = COMMANDCODE_EFFORT_OVERRIDES.get(value, value)


def _thinking_commandcode(body: dict, enabled: bool) -> None:
    if not enabled:
        body["reasoning_effort"] = "off"


MUSE_MAX_OK = ("muse-wonder-1.0", "muse-spark-1.3", "muse-ember-1.1", "muse-ember-1.0")


def _effort_muse(body: dict, value: str) -> None:
    # Every Muse chat model forces thinking and rejects "none" with a 400.
    if value == "none":
        value = "minimal"
    model = str(body.get("model") or "").lower()
    if value == "max" and model and not any(name in model for name in MUSE_MAX_OK):
        value = "xhigh"  # max is undocumented on Spark 1.2/1.1
    body["reasoning_effort"] = value


def _thinking_muse(body: dict, enabled: bool) -> None:
    # No off switch exists; "minimal" is the least thinking Muse accepts.
    if not enabled:
        body["reasoning_effort"] = "minimal"


def _thinking_ollama(body: dict, enabled: bool) -> None:
    if enabled:
        # Keep an explicitly chosen effort; otherwise "high" is the level
        # every named-level cloud model advertises.
        _enable_reasoning(body, "high")
    else:
        body["reasoning_effort"] = "none"


def _effort_alibaba(body: dict, value: str) -> None:
    # Qwen4 / Qwen3.8 take reasoning_effort; older Qwen models ignore it.
    # "none" is the portable disable spelling.
    if value == "none":
        body["enable_thinking"] = False
    else:
        body["reasoning_effort"] = value


def _thinking_alibaba(body: dict, enabled: bool) -> None:
    body["enable_thinking"] = enabled


def _thinking_nvidia(body: dict, enabled: bool) -> None:
    kwargs = dict(body.get("chat_template_kwargs") or {})
    kwargs["enable_thinking"] = enabled
    body["chat_template_kwargs"] = kwargs
    if not enabled:
        body["reasoning_effort"] = "none"


def _thinking_noop(body: dict, enabled: bool) -> None:
    pass


# One entry per provider. hosts/aliases only decide which entry applies;
# effort/thinking decide what goes into the request body.
PROVIDERS = {
    "openrouter": {
        "hosts": ("openrouter.ai",),
        "aliases": ("openrouter",),
        "effort": _effort_reasoning,
        "thinking": _thinking_reasoning,
    },
    "kilo": {
        "hosts": ("kilo.ai",),
        "aliases": ("kilo", "kilocode"),
        # Kilo is OpenRouter-compatible and advertises reasoning/include_reasoning.
        "effort": _effort_reasoning,
        "thinking": _thinking_reasoning,
    },
    "deepseek": {
        "hosts": ("deepseek.com",),
        "aliases": ("deepseek",),
        "effort": _effort_deepseek,
        "thinking": _thinking_type,
    },
    "opencode": {
        "hosts": ("opencode.ai",),
        "aliases": ("opencode", "zen"),
        # Zen documents per-model effort but not the request key; the OpenAI
        # standard field is the safest fallback.
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
    "zai": {
        "hosts": ("z.ai", "bigmodel.cn"),
        "aliases": ("zai", "z-ai", "zhipu", "glm"),
        "effort": _effort_zai,
        "thinking": _thinking_zai,
    },
    "nano-gpt": {
        "hosts": ("nano-gpt.com",),
        "aliases": ("nano-gpt", "nanogpt"),
        "effort": _effort_flat,
        # Docs: reasoning_effort=none disables; reasoning.enabled=true is a
        # neutral "on" for models that are off by default.
        "thinking": _thinking_nanogpt,
    },
    "commandcode": {
        "hosts": ("commandcode.ai",),
        "aliases": ("commandcode", "command-code"),
        "effort": _effort_commandcode,
        "thinking": _thinking_commandcode,
    },
    "ollama-cloud": {
        "hosts": ("ollama.com",),
        "aliases": ("ollama-cloud", "ollamacloud"),
        "effort": _effort_flat,
        # Local Ollama is skipped by _is_openai_compatible; only the cloud
        # endpoint reaches this entry.
        "thinking": _thinking_ollama,
    },
    "alibaba": {
        "hosts": ("aliyuncs.com", "qwencloudapi.com"),
        "aliases": ("alibaba", "qwen", "dashscope"),
        "effort": _effort_alibaba,
        "thinking": _thinking_alibaba,
    },
    "nvidia": {
        "hosts": ("nvidia.com",),
        "aliases": ("nvidia", "nim"),
        "effort": _effort_flat,
        # Hosted NIM rejects unknown top-level keys; chat_template_kwargs is
        # the documented enable/disable switch, none the fallback.
        "thinking": _thinking_nvidia,
    },
    "muse": {
        "hosts": ("meta.ai",),
        "aliases": ("muse",),
        "effort": _effort_muse,
        "thinking": _thinking_muse,
    },
    "kimi": {
        "hosts": ("moonshot.ai", "moonshot.cn", "kimi.ai"),
        "aliases": ("kimi", "moonshot", "moonshotai"),
        "effort": _effort_kimi,
        "thinking": _thinking_kimi,
    },
    "tencent": {
        "hosts": ("tencent.com",),
        "aliases": ("tencent", "hunyuan", "hy"),
        "effort": _effort_tencent,
        "thinking": _thinking_type,
    },
    "groq": {
        "hosts": ("groq.com",),
        "aliases": ("groq",),
        "effort": _effort_groq,
        "thinking": _thinking_groq,
    },
    "bedrock": {
        # Only Bedrock hosts; a bare amazonaws.com match would swallow every
        # AWS-hosted OpenAI-compatible endpoint.
        "hosts": (),
        "host_prefixes": ("bedrock-runtime.", "bedrock-mantle.", "bedrock."),
        "aliases": ("bedrock", "aws", "amazon-bedrock"),
        "effort": _effort_bedrock,
        "thinking": _thinking_bedrock,
    },
    "deepinfra": {
        "hosts": ("deepinfra.com",),
        "aliases": ("deepinfra",),
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
    "vertex": {
        "hosts": ("aiplatform.googleapis.com",),
        "host_suffixes": ("-aiplatform.googleapis.com",),
        "aliases": ("vertex", "vertex-ai", "google-vertex"),
        "effort": _effort_vertex,
        "thinking": _thinking_vertex,
    },
    "perplexity": {
        "hosts": ("perplexity.ai",),
        "aliases": ("perplexity", "pplx"),
        "effort": _effort_perplexity,
        "thinking": _thinking_perplexity,
    },
    "vercel": {
        "hosts": ("vercel.sh",),
        "aliases": ("vercel",),
        # Chat Completions accepts flat reasoning_effort, or the nested
        # reasoning object; the nested effort wins when both are present.
        "effort": _effort_flat,
        "thinking": _thinking_reasoning,
    },
    "huggingface": {
        "hosts": ("huggingface.co", "hf.co"),
        "aliases": ("huggingface", "hf"),
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
    "minimax": {
        "hosts": ("minimax.io", "minimaxi.com", "minimax.cn"),
        "aliases": ("minimax",),
        "effort": _effort_minimax,
        "thinking": _thinking_minimax,
    },
    "azure": {
        "hosts": ("openai.azure.com", "services.ai.azure.com"),
        "aliases": ("azure", "foundry", "azure-openai"),
        # Flat key on Chat Completions; nested reasoning.effort is Responses-only.
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
    "mistral": {
        "hosts": ("mistral.ai",),
        "aliases": ("mistral",),
        "effort": _effort_flat,
        # Unsupported levels are rejected (400), so "off" is only safe on
        # models whose ladder starts at none; others error visibly.
        "thinking": _thinking_flat,
    },
    "grok": {
        "hosts": ("api.x.ai", "api.grok.com", "x.ai", "grok.com"),
        "aliases": ("grok", "xai", "x-ai"),
        "effort": _effort_grok,
        # Only grok-4.3 accepts "none"; newer Groks force reasoning and 400.
        "thinking": _thinking_grok,
    },
    "openai": {
        "hosts": ("api.openai.com",),
        "aliases": ("openai",),
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
    "anthropic": {
        "hosts": ("api.anthropic.com",),
        "aliases": ("anthropic", "claude"),
        "effort": _effort_flat,
        "thinking": _thinking_noop,
    },
    "gemini": {
        "hosts": ("generativelanguage.googleapis.com",),
        "aliases": ("gemini",),
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
    "generic": {
        "hosts": (),
        "aliases": (),
        "effort": _effort_flat,
        "thinking": _thinking_flat,
    },
}


def _provider_for(base_url: Optional[str], *model_ids: str) -> str:
    """Pick a provider from the connection URL first, then a model-id prefix."""
    source = base_url if isinstance(base_url, str) else ""
    host = (urlparse(source).hostname or "").lower()
    if host:
        for name, cfg in PROVIDERS.items():
            # host_suffixes covers dash-prefixed regional hosts such as
            # us-central1-aiplatform.googleapis.com; host_prefixes covers
            # service-prefixed hosts such as bedrock-runtime.<region>.
            if (
                any(host == h or host.endswith("." + h) for h in cfg["hosts"])
                or any(host.endswith(s) for s in cfg.get("host_suffixes", ()))
                or any(host.startswith(p) for p in cfg.get("host_prefixes", ()))
            ):
                return name

    # A saved preset's own id may be arbitrary; its base_model_id carries the
    # connection prefix, so check every candidate id.
    for model_id in model_ids:
        prefix = model_id.split("/", 1)[0].lower() if model_id and "/" in model_id else ""
        if prefix:
            for name, cfg in PROVIDERS.items():
                if prefix in cfg["aliases"]:
                    return name
    return "generic"


def _is_openai_compatible(model: Optional[dict]) -> bool:
    return isinstance(model, dict) and ("urlIdx" in model or model.get("owned_by") == "openai")


def _base_model_id(model: Optional[dict]) -> str:
    info = model.get("info") if isinstance(model, dict) else None
    return str(info.get("base_model_id") or "") if isinstance(info, dict) else ""


async def _connection_url(model: Optional[dict], request) -> Optional[str]:
    """Base URL of the OpenAI-compatible connection serving this model, if known."""
    if not isinstance(model, dict):
        return None
    base_url = model.get("base_url")
    if isinstance(base_url, str) and base_url:
        return base_url

    idx = model.get("urlIdx")
    if idx is None and request is not None:
        # A workspace preset has no urlIdx; its base model does.
        try:
            base_id = _base_model_id(model)
            if base_id:
                base = (getattr(request.app.state, "MODELS", None) or {}).get(base_id) or {}
                idx = base.get("urlIdx")
        except Exception:
            idx = None

    if not isinstance(idx, int) or request is None:
        return None
    try:
        # Same config the chat router reads; kept optional so the filter never
        # breaks a request if this internal moves.
        from open_webui.models.config import Config

        urls = await Config.get("openai.api_base_urls") or []
        return urls[idx] if 0 <= idx < len(urls) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


class Filter:
    class Valves(BaseModel):
        debug: bool = Field(
            default=False,
            description="Log the detected provider and the parameters injected for each request.",
        )

    class UserValves(BaseModel):
        enable_model_variant_override: bool = Field(
            default=True,
            description="Master switch. When off, this filter leaves every request untouched.",
        )
        thinking_variant: Literal[
            "default", "none", "minimal", "low", "medium", "high", "xhigh", "max"
        ] = Field(
            default="default",
            description="Reasoning effort to request. 'default' sends nothing.",
        )
        toggle_thinking: Literal["default", "on", "off"] = Field(
            default="default",
            description="Explicitly enable or disable the thinking phase. 'default' sends nothing.",
        )

    def __init__(self):
        self.valves = self.Valves()

    async def inlet(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __model__: Optional[dict] = None,
        __request__=None,
    ) -> dict:
        user_valves = (__user__ or {}).get("valves")
        if user_valves is None:
            return body
        if not getattr(user_valves, "enable_model_variant_override", True):
            return body

        effort = getattr(user_valves, "thinking_variant", "default")
        thinking = getattr(user_valves, "toggle_thinking", "default")
        if effort == "default" and thinking == "default":
            return body

        model_id = str(body.get("model") or "")
        model = __model__ if isinstance(__model__, dict) else {}
        base_url = await _connection_url(model, __request__)
        provider = _provider_for(
            base_url,
            model_id,
            str(model.get("id") or ""),
            _base_model_id(model),
        )

        # Unknown endpoint and not an OpenAI-compatible model: leave it alone.
        if provider == "generic" and not _is_openai_compatible(__model__):
            return body

        cfg = PROVIDERS.get(provider, PROVIDERS["generic"])

        # A preset's own id says nothing about the model family; shape with the
        # resolved base id, then restore the outgoing id.
        family_model = _base_model_id(model)
        outgoing_model = body.get("model")
        swapped = bool(family_model) and family_model != outgoing_model
        if swapped:
            body["model"] = family_model
        try:
            # "Thinking on" beats an effort of none, otherwise the effort would
            # immediately switch off what the toggle just asked for.
            if effort != "default" and not (thinking == "on" and effort == "none"):
                cfg["effort"](body, effort)
            if thinking != "default":
                # Applied last: thinking wins where both touch the same key.
                cfg["thinking"](body, thinking == "on")
        finally:
            if swapped:
                if outgoing_model is None:
                    body.pop("model", None)
                else:
                    body["model"] = outgoing_model

        if self.valves.debug:
            log.info(
                "reasoning-controls provider=%s model=%s effort=%s thinking=%s",
                provider,
                model_id,
                effort,
                thinking,
            )
        return body


# ---------------------------------------------------------------------------
# Smoke test: python3 owui_reasoning_controls.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    assert _provider_for("https://openrouter.ai/api/v1", "openrouter/x/y") == "openrouter"
    assert _provider_for("https://api.deepseek.com/v1", "deepseek/deepseek-flash") == "deepseek"
    assert _provider_for("https://api.kilo.ai/api/gateway", "kilo/z-ai/glm-5.2") == "kilo"
    assert _provider_for("https://opencode.ai/zen/v1", "opencode/glm-5.3") == "opencode"
    assert _provider_for("https://api.z.ai/api/paas/v4", "zai/glm-5.3") == "zai"
    assert _provider_for("http://localhost:11434/v1", "llama3") == "generic"

    body = {}
    PROVIDERS["openrouter"]["effort"](body, "high")
    PROVIDERS["openrouter"]["thinking"](body, False)
    assert body == {"reasoning": {"effort": "high", "enabled": False}}, body

    body = {}
    PROVIDERS["deepseek"]["effort"](body, "medium")
    PROVIDERS["deepseek"]["thinking"](body, False)
    assert body == {"reasoning_effort": "high", "thinking": {"type": "disabled"}}, body

    body = {}
    PROVIDERS["zai"]["thinking"](body, True)
    assert body == {"thinking": {"type": "enabled"}}, body

    body = {}
    PROVIDERS["opencode"]["thinking"](body, False)
    assert body == {"reasoning_effort": "none"}, body

    print("ok")
