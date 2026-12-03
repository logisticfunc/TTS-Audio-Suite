"""Exercise Qwen cache policy without importing unrelated engines or weights."""
import importlib.util
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytestmark = pytest.mark.unit

helper_spec = importlib.util.spec_from_file_location(
    "qwen3_contract_helpers", Path(__file__).with_name("test_qwen3_mps_contract.py")
)
helpers = importlib.util.module_from_spec(helper_spec)
helper_spec.loader.exec_module(helpers)
SUITE, definitions = helpers.SUITE, helpers.definitions


class AudioCacheContract(unittest.TestCase):
    def adapter(self, cached=None):
        env = {}
        definitions(SUITE / "engines/adapters/qwen3_tts_adapter.py", {"Qwen3TTSEngineAdapter"}, env)
        cls = env["Qwen3TTSEngineAdapter"]
        adapter = cls.__new__(cls)
        adapter.audio_cache = Mock()
        adapter.audio_cache.generate_cache_key.return_value = "key"
        adapter.audio_cache.get_cached_audio.return_value = cached
        adapter._create_progress_bar = lambda *args: None
        adapter._convert_output_to_tensor = lambda wavs, sr: wavs[0]
        adapter._extract_voice_reference = lambda ref: (None, "", False, None)
        engine = Mock()
        for name in ("custom_voice", "voice_design", "voice_clone"):
            getattr(engine, "generate_" + name).return_value = (["fresh"], 24000)
        adapter._get_engine = lambda: engine
        return adapter, engine

    def generate(self, adapter, mode, **params):
        params = {"instruct": "calm", **params}
        method = getattr(adapter, "_generate_" + mode)
        if mode == "voice_clone":
            module = types.ModuleType("utils.audio.audio_hash")
            module.generate_stable_audio_component = Mock()
            with patch.dict(sys.modules, {module.__name__: module}):
                return method("hello", None, params)
        return method("hello", params)

    def test_disabled_ignores_existing_audio(self):
        for mode in ("custom_voice", "voice_design", "voice_clone"):
            with self.subTest(mode=mode):
                adapter, engine = self.adapter(("old", 1.0))
                self.assertEqual(self.generate(adapter, mode, enable_audio_cache=False), "fresh")
                getattr(engine, "generate_" + mode).assert_called_once()
                adapter.audio_cache.get_cached_audio.assert_not_called()
                adapter.audio_cache.cache_audio.assert_not_called()

    def test_disabled_does_not_populate_empty_cache(self):
        for mode in ("custom_voice", "voice_design", "voice_clone"):
            with self.subTest(mode=mode):
                adapter, engine = self.adapter()
                self.assertEqual(self.generate(adapter, mode, enable_audio_cache=False), "fresh")
                getattr(engine, "generate_" + mode).assert_called_once()
                adapter.audio_cache.get_cached_audio.assert_not_called()
                adapter.audio_cache.cache_audio.assert_not_called()

    def test_enabled_and_legacy_default_reuse_audio(self):
        for mode in ("custom_voice", "voice_design", "voice_clone"):
            for params in ({}, {"enable_audio_cache": True}):
                with self.subTest(mode=mode, params=params):
                    adapter, engine = self.adapter(("old", 1.0))
                    self.assertEqual(self.generate(adapter, mode, **params), "old")
                    getattr(engine, "generate_" + mode).assert_not_called()
                    adapter.audio_cache.cache_audio.assert_not_called()

    def test_enabled_miss_saves_generated_audio(self):
        for mode in ("custom_voice", "voice_design", "voice_clone"):
            with self.subTest(mode=mode):
                adapter, engine = self.adapter()
                self.assertEqual(self.generate(adapter, mode, enable_audio_cache=True), "fresh")
                getattr(engine, "generate_" + mode).assert_called_once()
                adapter.audio_cache.cache_audio.assert_called_once()

    def test_processor_forwards_request_policy_without_mutating_config(self):
        discovery = types.ModuleType("utils.voice.discovery")
        discovery.get_available_characters = lambda: []
        discovery.voice_discovery = types.SimpleNamespace(
            get_character_aliases=lambda: {}, get_character_language_defaults=lambda: {},
        )
        parser = Mock()
        parser.parse_text_segments.return_value = []
        env = {"re": re, "character_parser": parser}
        definitions(SUITE / "nodes/qwen3_tts/qwen3_tts_processor.py", {"Qwen3TTSProcessor"}, env)
        cls = env["Qwen3TTSProcessor"]
        processor = cls.__new__(cls)
        processor.config = {}
        processor._process_character_switching = Mock(return_value=[])
        with patch.dict(sys.modules, {discovery.__name__: discovery}):
            for enabled in (False, True, False):
                processor.process_text("hello", {}, 1485, enable_audio_cache=enabled)
                params = processor._process_character_switching.call_args.args[2]
                self.assertIs(params["enable_audio_cache"], enabled)
                self.assertEqual(processor.config, {})
            processor.process_text("hello", {}, 1485)
            self.assertIs(processor._process_character_switching.call_args.args[2]["enable_audio_cache"], True)


if __name__ == "__main__":
    unittest.main()
