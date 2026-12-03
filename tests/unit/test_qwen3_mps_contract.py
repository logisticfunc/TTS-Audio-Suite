"""Exercise the real proxy/ComfyUI lifecycle without loading a speech model."""
import ast
import io
import json
import logging
import sys
import types
import traceback
import unittest
import weakref
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.unit

SUITE = Path(__file__).resolve().parents[2]
COMFY = Path(run_path(str(SUITE / "tests/env_config.py"))["COMFYUI_ROOT"])


def definitions(path, names, env):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes += [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"), env)


class Session:
    def __init__(self):
        self.close_calls = 0
        self._process = types.SimpleNamespace(poll=lambda: None)

    def close(self):
        self.close_calls += 1
        self._process = None


class RuntimeContract(unittest.TestCase):
    def test_two_mps_unload_cycles(self):
        mm = types.ModuleType("comfy.model_management")
        comfy = types.ModuleType("comfy")
        comfy.model_management = mm
        mm.__dict__.update(
            torch=torch, weakref=weakref, sys=sys, logging=logging,
            cleanup_models=lambda: None, cleanup_models_gc=lambda: None,
            detail=lambda *a: None, current_loaded_models=[], DISABLE_SMART_MEMORY=False,
            get_free_memory=lambda d, torch_free_too=False: (1, 0) if torch_free_too else 1,
            soft_empty_cache=lambda: None, VRAMState=types.SimpleNamespace(HIGH_VRAM=1),
            vram_state=0, get_all_torch_devices=lambda: [torch.device("mps")],
        )
        definitions(COMFY / "comfy/model_management.py", {"LoadedModel", "free_memory", "unload_all_models"}, mm.__dict__)
        env = {"torch": torch, "weakref": weakref}
        definitions(SUITE / "utils/runtimes/qwen3_tts_proxy.py", {"Qwen3TTSIsolatedProxy"}, env)
        proxy = env["Qwen3TTSIsolatedProxy"].__new__(env["Qwen3TTSIsolatedProxy"])
        proxy.device = proxy.current_device = "mps"
        proxy.parent = None
        proxy.model = proxy
        proxy._estimated_memory_size = 10 * 1024**3
        proxy._comfy_loaded_model = proxy._comfy_model_management = None
        proxy._session = Session()
        proxy._initialized = True
        proxy.load_device = proxy.current_loaded_device()

        def initialize():
            proxy._initialized = True
            proxy._session._process = types.SimpleNamespace(poll=lambda: None)

        proxy._initialize_remote_engine = initialize
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}):
            try:
                class OtherLoadedModel:
                    def __eq__(self, other):
                        raise AssertionError("Registration must compare tracker identity")

                mm.current_loaded_models.append(OtherLoadedModel())
                proxy._register_with_comfy_model_management()
                mm.current_loaded_models.pop(1)
                for cycle in (1, 2):
                    proxy._ensure_remote_engine()
                    self.assertEqual(len(mm.current_loaded_models), 1)
                    mm.unload_all_models()
                    self.assertEqual(proxy._session.close_calls, cycle)
                    self.assertFalse(proxy._initialized)
                    self.assertEqual(mm.current_loaded_models, [])
            finally:
                proxy.cleanup()

    def test_adapter_passes_seed_to_generation(self):
        env = {"torch": torch}
        definitions(SUITE / "engines/adapters/qwen3_tts_adapter.py", {"Qwen3TTSEngineAdapter"}, env)
        definitions(SUITE / "utils/runtimes/qwen3_tts_proxy.py", {"Qwen3TTSIsolatedProxy"}, env)
        cls = env["Qwen3TTSIsolatedProxy"]
        proxy = cls.__new__(cls)
        proxy._comfy_model_management = proxy._comfy_loaded_model = None
        proxy._session = Session()
        payloads = []
        proxy._run_generation = lambda action, payload: (payloads.append(payload) or [0.0], 24000)
        cls = env["Qwen3TTSEngineAdapter"]
        adapter = cls.__new__(cls)
        adapter.current_model_type = "CustomVoice"
        adapter._get_engine = lambda: proxy
        adapter._create_progress_bar = lambda *a: None
        adapter._convert_output_to_tensor = lambda wavs, sr: wavs
        adapter.audio_cache = types.SimpleNamespace(
            generate_cache_key=lambda *a, **kw: "key", get_cached_audio=lambda key: None,
            _calculate_duration=lambda *a: 0, cache_audio=lambda *a: None,
        )
        adapter.generate_with_pause_tags("test", None, {"seed": 1485, "speaker": "Serena", "language": "Chinese"}, process_pauses=False)
        self.assertEqual(payloads[0].get("seed"), 1485)

    def test_engine_seeds_after_loading(self):
        env = {"torch": torch}
        definitions(SUITE / "engines/qwen3_tts/qwen3_tts.py", {"Qwen3TTSEngine"}, env)
        cls = env["Qwen3TTSEngine"]
        engine = cls.__new__(cls)
        engine._ensure_model_loaded = lambda: torch.manual_seed(999)
        engine._check_and_reload_device = lambda: None
        received = []
        engine._model = types.SimpleNamespace(generate_custom_voice=lambda **kw: (received.append((torch.initial_seed(), kw)) or [], 24000))
        engine.generate_custom_voice("test", "Chinese", "Serena", seed=1485)
        self.assertEqual(received[0][0], 1485)
        self.assertNotIn("seed", received[0][1])

    def test_worker_forwards_seed_to_engine(self):
        seen = []

        class Engine:
            def __init__(self, **kwargs):
                pass

            def generate_custom_voice(self, **kwargs):
                seen.append(kwargs)
                return [], 24000

        module = types.ModuleType("engines.qwen3_tts.qwen3_tts")
        module.Qwen3TTSEngine = Engine
        env = {
            "torch": torch, "sys": sys, "json": json, "traceback": traceback,
            "_ensure_windows_compiler_env": lambda: None,
            "_build_streamer": lambda *a: None, "_save_generation_result": lambda *a: None,
            "_emit": lambda *a: None, "RuntimeJobResponse": lambda **kw: kw,
        }
        definitions(SUITE / "utils/runtimes/workers/qwen3_tts_worker.py", {"main"}, env)
        messages = [{"action": "initialize"}, {"action": "generate_custom_voice", "payload": {"text": "test", "seed": 1485, "output_path": "unused"}}, {"action": "shutdown"}]
        original_stdout = sys.stdout
        with patch.dict(sys.modules, {"engines.qwen3_tts.qwen3_tts": module}), patch.object(sys, "stdin", io.StringIO("\n".join(json.dumps(x) for x in messages))):
            try:
                self.assertEqual(env["main"](), 0)
            finally:
                sys.stdout = original_stdout
        self.assertEqual(seen[0]["seed"], 1485)


if __name__ == "__main__":
    unittest.main()
