"""Tests for the Reasoning Controls filter. Run: python -m unittest -v"""

import copy
import unittest
from typing import get_args

from owui_reasoning_controls import (
    DEEPSEEK_EFFORT_OVERRIDES,
    Filter,
    PROVIDERS,
    _effort_commandcode,
    _effort_flat,
    _effort_bedrock,
    _effort_grok,
    _effort_groq,
    _effort_kimi,
    _effort_minimax,
    _effort_muse,
    _effort_perplexity,
    _effort_tencent,
    _effort_vertex,
    _effort_zai,
    _connection_url,
    _provider_for,
    _thinking_bedrock,
    _thinking_grok,
    _thinking_groq,
    _thinking_kimi,
    _thinking_minimax,
    _thinking_muse,
    _thinking_ollama,
    _thinking_perplexity,
    _thinking_vertex,
    _thinking_zai,
)


class ProviderDetectionTest(unittest.TestCase):
    def test_hosts(self):
        cases = {
            "https://openrouter.ai/api/v1": "openrouter",
            "https://api.deepseek.com/v1": "deepseek",
            "https://api.kilo.ai/api/gateway": "kilo",
            "https://opencode.ai/zen/v1": "opencode",
            "https://api.z.ai/api/paas/v4": "zai",
            "https://open.bigmodel.cn/api/paas/v4": "zai",
            "https://api.nano-gpt.com/api/v1": "nano-gpt",
            "https://api.x.ai/v1": "grok",
            "https://api.mistral.ai/v1": "mistral",
            "https://integrate.api.nvidia.com/v1": "nvidia",
            "https://dashscope.aliyuncs.com/compatible-mode/v1": "alibaba",
            "https://api.commandcode.ai/provider/v1": "commandcode",
            "https://ollama.com/v1": "ollama-cloud",
            "https://api.meta.ai/v1": "muse",
            "https://api.openai.com/v1": "openai",
            "https://api.anthropic.com/v1": "anthropic",
            "https://generativelanguage.googleapis.com/v1beta": "gemini",
            "https://api.groq.com/openai/v1": "groq",
            "https://api.moonshot.ai/v1": "kimi",
            "https://api.hunyuan.cloud.tencent.com/v1": "tencent",
            "https://myres.openai.azure.com/openai/v1": "azure",
            "https://router.huggingface.co/v1": "huggingface",
            "https://api.minimax.io/v1": "minimax",
            "https://ai-gateway.vercel.sh/v1": "vercel",
            "https://api.perplexity.ai/v1": "perplexity",
            "https://aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi": "vertex",
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi": "vertex",
            "https://api.deepinfra.com/v1/openai": "deepinfra",
            "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1": "bedrock",
            "https://bedrock-mantle.us-east-1.amazonaws.com/openai/v1": "bedrock",
            "http://localhost:11434/v1": "generic",
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(_provider_for(url, ""), expected)

    def test_non_string_url_falls_back_to_prefix(self):
        self.assertEqual(_provider_for(123, "openrouter/x/y"), "openrouter")

    def test_prefix_fallback(self):
        self.assertEqual(_provider_for(None, "openrouter/x/y"), "openrouter")
        self.assertEqual(_provider_for(None, "zai/glm-5.3"), "zai")
        self.assertEqual(_provider_for(None, "zen/glm-5.3"), "opencode")
        self.assertEqual(_provider_for(None, "plain-model"), "generic")

    def test_vendor_aliases_do_not_route_models(self):
        self.assertEqual(_provider_for(None, "meta/llama-3.1-8b-instruct"), "generic")
        self.assertEqual(_provider_for(None, "google/gemma-4-31b-it"), "generic")

    def test_preset_base_model_id(self):
        self.assertEqual(_provider_for(None, "my-preset", "openrouter/x/y"), "openrouter")

    def test_non_bedrock_aws_host_is_not_bedrock(self):
        self.assertEqual(_provider_for("https://s3.us-west-2.amazonaws.com", ""), "generic")

    def test_every_provider_with_a_host_matches_it(self):
        for name, cfg in PROVIDERS.items():
            if not cfg["hosts"]:
                continue
            with self.subTest(provider=name):
                self.assertEqual(_provider_for(f"https://{cfg['hosts'][0]}", ""), name)

    def test_hosts_are_unique(self):
        seen = {}
        for name, cfg in PROVIDERS.items():
            for host in cfg["hosts"]:
                with self.subTest(host=host):
                    self.assertNotIn(host, seen)
                    seen[host] = name


class ShapeTest(unittest.TestCase):
    def test_deepseek_effort_map_is_reachable_and_valid(self):
        allowed = set(get_args(Filter.UserValves.model_fields["thinking_variant"].annotation))
        for key, value in DEEPSEEK_EFFORT_OVERRIDES.items():
            with self.subTest(key=key):
                self.assertIn(key, allowed)  # the dropdown can actually pick it
                self.assertIn(value, {"none", "low", "high", "max"})

    def test_unknown_effort_passes_through(self):
        body = {}
        _effort_flat(body, "banana")
        self.assertEqual(body["reasoning_effort"], "banana")

    def test_user_valve_defaults(self):
        valves = Filter.UserValves()
        self.assertTrue(valves.enable_model_variant_override)
        self.assertEqual(valves.thinking_variant, "default")
        self.assertEqual(valves.toggle_thinking, "default")
        for name in ("enable_model_variant_override", "thinking_variant", "toggle_thinking"):
            with self.subTest(valve=name):
                self.assertTrue(Filter.UserValves.model_fields[name].description)

    def test_all_requested_providers_exist(self):
        for name in (
            "bedrock", "vertex", "azure", "groq", "deepinfra", "huggingface",
            "perplexity", "kimi", "minimax", "tencent", "vercel",
        ):
            with self.subTest(provider=name):
                self.assertIn(name, PROVIDERS)

    def test_bedrock_clamps_per_family(self):
        body = {"model": "bedrock/us.openai.gpt-oss-120b-1:0"}
        _effort_bedrock(body, "max")
        self.assertEqual(body["reasoning_effort"], "high")

    def test_bedrock_skips_unsupported_family(self):
        body = {"model": "bedrock/anthropic.claude-sonnet-5"}
        _effort_bedrock(body, "high")
        _thinking_bedrock(body, False)
        self.assertEqual(body, {"model": "bedrock/anthropic.claude-sonnet-5"})

    def test_thinking_on_replaces_none_but_keeps_level(self):
        body = {"model": "bedrock/us.openai.gpt-5", "reasoning_effort": "none"}
        _thinking_bedrock(body, True)
        self.assertEqual(body["reasoning_effort"], "medium")

        body = {"model": "bedrock/us.openai.gpt-5"}
        _thinking_bedrock(body, True)
        self.assertEqual(body["reasoning_effort"], "medium")

        body = {"model": "bedrock/us.openai.gpt-5", "reasoning_effort": "off"}
        _thinking_bedrock(body, True)
        self.assertEqual(body["reasoning_effort"], "medium")

        body = {"model": "bedrock/us.openai.gpt-5", "reasoning_effort": "high"}
        _thinking_bedrock(body, True)
        self.assertEqual(body["reasoning_effort"], "high")

        body = {"model": "gpt-oss:120b", "reasoning_effort": "none"}
        _thinking_ollama(body, True)
        self.assertEqual(body["reasoning_effort"], "high")

        body = {"model": "gpt-oss:120b", "reasoning_effort": "medium"}
        _thinking_ollama(body, True)
        self.assertEqual(body["reasoning_effort"], "medium")

    def test_bedrock_thinking_uses_family_floor(self):
        body = {"model": "bedrock/us.zai.glm-5.4"}
        _thinking_bedrock(body, False)
        self.assertEqual(body["reasoning_effort"], "low")

    def test_zai_forced_family_is_clamped(self):
        body = {"model": "zai/glm-5.3"}
        _effort_zai(body, "medium")
        self.assertEqual(body["reasoning_effort"], "high")
        _thinking_zai(body, False)
        self.assertNotIn("thinking", body)

    def test_zai_47_never_sends_none(self):
        body = {"model": "zai/glm-4.7"}
        _effort_zai(body, "none")
        self.assertEqual(body["reasoning_effort"], "low")

    def test_zai_older_family_keeps_full_range(self):
        body = {"model": "zai/glm-5.2"}
        _effort_zai(body, "none")
        self.assertEqual(body["reasoning_effort"], "none")
        _thinking_zai(body, False)
        self.assertEqual(body["thinking"], {"type": "disabled"})

    def test_muse_never_sends_none(self):
        body = {"model": "muse-wonder-1.0"}
        _effort_muse(body, "none")
        self.assertEqual(body["reasoning_effort"], "minimal")
        _thinking_muse(body, False)
        self.assertEqual(body["reasoning_effort"], "minimal")

    def test_muse_clamps_max_per_model(self):
        body = {"model": "muse/muse-spark-1.2"}
        _effort_muse(body, "max")
        self.assertEqual(body["reasoning_effort"], "xhigh")
        body = {"model": "muse/muse-wonder-1.0"}
        _effort_muse(body, "max")
        self.assertEqual(body["reasoning_effort"], "max")

    def test_grok_none_only_on_43(self):
        body = {"model": "grok/grok-4.7"}
        _effort_grok(body, "none")
        self.assertNotIn("reasoning_effort", body)
        _thinking_grok(body, False)
        self.assertNotIn("reasoning_effort", body)

        body = {"model": "grok/grok-4.3"}
        _effort_grok(body, "none")
        self.assertEqual(body["reasoning_effort"], "none")

    def test_kimi_effort_only_on_k3(self):
        body = {"model": "kimi/kimi-k2.6"}
        _effort_kimi(body, "high")
        self.assertNotIn("reasoning_effort", body)
        body = {"model": "kimi/kimi-k3"}
        _effort_kimi(body, "medium")
        self.assertEqual(body["reasoning_effort"], "high")

    def test_kimi_forced_models_skip_thinking(self):
        body = {"model": "kimi/kimi-k3"}
        _thinking_kimi(body, False)
        self.assertNotIn("thinking", body)
        body = {"model": "kimi/kimi-k2.6"}
        _thinking_kimi(body, False)
        self.assertEqual(body["thinking"], {"type": "disabled"})

    def test_vertex_gemini_disables_to_minimal(self):
        body = {"model": "google/gemini-3.5-flash"}
        _thinking_vertex(body, False)
        self.assertEqual(
            body["extra_body"]["google"]["thinking_config"], {"thinking_level": "minimal"}
        )
        self.assertNotIn("reasoning_effort", body)

    def test_vertex_open_models_use_enable_thinking(self):
        body = {"model": "zai-org/glm-5.2-maas"}
        _thinking_vertex(body, False)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_vertex_gemini_pro_floors(self):
        body = {"model": "google/gemini-2.5-pro"}
        _thinking_vertex(body, False)
        self.assertEqual(body["extra_body"]["google"]["thinking_config"], {"thinking_budget": -1})

        body = {"model": "google/gemini-2.5-flash"}
        _thinking_vertex(body, False)
        self.assertEqual(body["extra_body"]["google"]["thinking_config"], {"thinking_budget": 0})

        body = {"model": "google/gemini-3-pro"}
        _thinking_vertex(body, False)
        self.assertEqual(body["extra_body"]["google"]["thinking_config"], {"thinking_level": "low"})

        body = {"model": "google/gemini-3-flash"}
        _thinking_vertex(body, False)
        self.assertEqual(body["extra_body"]["google"]["thinking_config"], {"thinking_level": "minimal"})

    def test_perplexity_sonar_is_narrowed(self):
        body = {"model": "sonar-reasoning-pro"}
        _effort_perplexity(body, "max")
        self.assertEqual(body["reasoning_effort"], "high")
        _thinking_perplexity(body, False)
        self.assertEqual(body["reasoning_effort"], "high")

    def test_perplexity_orchestrator_can_disable(self):
        body = {"model": "gpt-5.4"}
        _thinking_perplexity(body, False)
        self.assertEqual(body["reasoning_effort"], "none")

    def test_minimax_skips_none_and_forced_models(self):
        body = {"model": "minimax/minimax-m4"}
        _effort_minimax(body, "none")
        self.assertNotIn("reasoning_effort", body)
        _thinking_minimax(body, False)
        self.assertNotIn("thinking", body)

    def test_minimax_m3_can_disable(self):
        body = {"model": "minimax/minimax-m3"}
        _thinking_minimax(body, False)
        self.assertEqual(body["thinking"], {"type": "disabled"})

    def test_groq_clamps_per_family(self):
        body = {"model": "openai/gpt-oss-120b"}
        _effort_groq(body, "max")
        self.assertEqual(body["reasoning_effort"], "high")
        body = {"model": "qwen/qwen3.8-27b"}
        _effort_groq(body, "xhigh")
        self.assertEqual(body["reasoning_effort"], "high")

    def test_groq_thinking_differs_by_family(self):
        body = {"model": "qwen/qwen3.8-27b"}
        _thinking_groq(body, False)
        self.assertEqual(body["reasoning_effort"], "none")
        body = {"model": "openai/gpt-oss-120b"}
        _thinking_groq(body, False)
        self.assertEqual(body["include_reasoning"], False)

    def test_tencent_effort_mapping(self):
        body = {}
        _effort_tencent(body, "medium")
        self.assertEqual(body["reasoning_effort"], "high")

    def test_commandcode_uses_off(self):
        body = {"model": "commandcode/x"}
        _effort_commandcode(body, "none")
        self.assertEqual(body["reasoning_effort"], "off")

    def test_ollama_keeps_chosen_effort_when_enabling(self):
        body = {"model": "gpt-oss:120b"}
        _effort_flat(body, "medium")
        _thinking_ollama(body, True)
        self.assertEqual(body["reasoning_effort"], "medium")
        _thinking_ollama(body, False)
        self.assertEqual(body["reasoning_effort"], "none")

    def test_filter_hooks_exist(self):
        self.assertTrue(callable(Filter.inlet))
        self.assertTrue(hasattr(Filter, "Valves"))
        self.assertTrue(hasattr(Filter, "UserValves"))


class ProviderTableTest(unittest.TestCase):
    def test_every_provider_shapes_a_body(self):
        for name, cfg in PROVIDERS.items():
            with self.subTest(provider=name):
                self.assertTrue(callable(cfg["effort"]))
                self.assertTrue(callable(cfg["thinking"]))
                body = {"model": "vendor/model"}
                cfg["effort"](body, "high")
                cfg["thinking"](body, False)
                self.assertIsInstance(body, dict)


class InletTest(unittest.IsolatedAsyncioTestCase):
    def make(self, **kwargs):
        return Filter.UserValves(**kwargs)

    async def test_default_changes_nothing(self):
        body = {"model": "openrouter/x/y"}
        out = await Filter().inlet(body, __user__={"valves": self.make()}, __model__={"id": "openrouter/x/y"})
        self.assertEqual(out, {"model": "openrouter/x/y"})

    async def test_master_switch_off(self):
        body = {"model": "openrouter/x/y"}
        valves = self.make(enable_model_variant_override=False, thinking_variant="high")
        out = await Filter().inlet(body, __user__={"valves": valves}, __model__={"id": "openrouter/x/y"})
        self.assertEqual(out, {"model": "openrouter/x/y"})

    async def test_openrouter_effort(self):
        body = {"model": "openrouter/x/y"}
        valves = self.make(thinking_variant="high")
        out = await Filter().inlet(body, __user__={"valves": valves}, __model__={"id": "openrouter/x/y"})
        self.assertEqual(out["reasoning"], {"effort": "high"})

    async def test_deepseek_thinking_off(self):
        body = {"model": "deepseek/deepseek-flash"}
        valves = self.make(toggle_thinking="off")
        out = await Filter().inlet(body, __user__={"valves": valves}, __model__={"id": "deepseek/deepseek-flash"})
        self.assertEqual(out["thinking"], {"type": "disabled"})

    async def test_thinking_on_beats_effort_none(self):
        body = {"model": "opencode/glm-5.3"}
        valves = self.make(thinking_variant="none", toggle_thinking="on")
        out = await Filter().inlet(body, __user__={"valves": valves}, __model__={"id": "opencode/glm-5.3"})
        self.assertNotIn("reasoning_effort", out)

    async def test_unknown_non_openai_model_untouched(self):
        body = {"model": "llama3"}
        valves = self.make(thinking_variant="high")
        out = await Filter().inlet(
            body, __user__={"valves": valves}, __model__={"id": "llama3", "owned_by": "ollama"}
        )
        self.assertEqual(out, {"model": "llama3"})

    async def test_malformed_reasoning_field_does_not_crash(self):
        body = {"model": "openrouter/x/y", "reasoning": "high"}
        valves = self.make(thinking_variant="high")
        out = await Filter().inlet(
            body, __user__={"valves": valves}, __model__={"id": "openrouter/x/y", "owned_by": "openai"}
        )
        self.assertEqual(out["reasoning"], {"effort": "high"})

    async def test_connection_url_ignores_non_string(self):
        self.assertEqual(await _connection_url({"base_url": "https://x.ai/v1"}, None), "https://x.ai/v1")
        self.assertIsNone(await _connection_url({"base_url": 123}, None))
        self.assertIsNone(await _connection_url(None, None))

    async def test_preset_family_is_used_for_shaping(self):
        body = {"model": "my-preset"}
        valves = self.make(toggle_thinking="off")
        out = await Filter().inlet(
            body,
            __user__={"valves": valves},
            __model__={
                "id": "my-preset",
                "owned_by": "openai",
                "info": {"base_model_id": "bedrock/us.zai.glm-5.4"},
            },
        )
        self.assertEqual(out["model"], "my-preset")
        self.assertEqual(out["reasoning_effort"], "low")

    async def test_inlet_works_for_every_provider(self):
        for name in PROVIDERS:
            model_id = f"{name}/test-model"
            valves = self.make(thinking_variant="high", toggle_thinking="off")
            with self.subTest(provider=name):
                out = await Filter().inlet(
                    {"model": model_id},
                    __user__={"valves": valves},
                    __model__={"id": model_id, "owned_by": "openai"},
                )
                self.assertIsInstance(out, dict)

    async def test_inlet_is_idempotent(self):
        for name in PROVIDERS:
            model_id = f"{name}/test-model"
            valves = self.make(thinking_variant="high", toggle_thinking="off")
            filt = Filter()
            once = copy.deepcopy(
                await filt.inlet(
                    {"model": model_id}, __user__={"valves": valves}, __model__={"id": model_id, "owned_by": "openai"}
                )
            )
            twice = await filt.inlet(
                copy.deepcopy(once), __user__={"valves": valves}, __model__={"id": model_id, "owned_by": "openai"}
            )
            with self.subTest(provider=name):
                self.assertEqual(once, twice)


if __name__ == "__main__":
    unittest.main()
