"""
Unit tests for pure helpers in loader.py and gguf.py.
"""

import pytest

import config
import gguf


class TestBuildLlamaCppPrompt:
    def test_single_user_message(self):
        prompt = gguf.build_llama_cpp_prompt([{"role": "user", "content": "hello"}])
        assert "<|user|>\nhello" in prompt
        assert prompt.endswith("<|assistant|>")

    def test_system_user_assistant(self):
        prompt = gguf.build_llama_cpp_prompt([
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hey"},
        ])
        assert "<|system|>\nbe terse" in prompt
        assert "<|user|>\nhi" in prompt
        assert "<|assistant|>\nhey" in prompt
        assert prompt.endswith("<|assistant|>")

    def test_unknown_role_defaults_to_user(self):
        prompt = gguf.build_llama_cpp_prompt([{"role": "tool", "content": "x"}])
        assert "<|user|>\nx" in prompt


def test_gguf_quant_selection_excludes_auxiliary_files(tmp_path):
    from loader import _prefer_best_quant_file

    model = tmp_path / "model-Q4_K_M.gguf"
    model.write_bytes(b"model")
    (tmp_path / "mmproj-BF16.gguf").write_bytes(b"projector")
    (tmp_path / "mtp-model-f16.gguf").write_bytes(b"draft")
    assert _prefer_best_quant_file(str(model)) == str(model)
    assert _prefer_best_quant_file(str(tmp_path)) == str(model)


class TestBuildMaxMemory:
    """Test the layer-split helper used by _load_transformers."""

    def test_max_memory_includes_gpu_when_available(self, monkeypatch):
        # Mock torch.cuda.is_available to True
        class _MockTorch:
            class cuda:
                @staticmethod
                def is_available():
                    return True

        monkeypatch.setattr(config, "torch", _MockTorch)
        monkeypatch.setattr(config, "MAX_GPU_MEMORY", "12GiB")
        monkeypatch.setattr(config, "MAX_CPU_MEMORY", "32GiB")
        from quant import build_max_memory
        mm = build_max_memory()
        assert mm[0] == "12GiB"
        assert mm["cpu"] == "32GiB"

    def test_max_memory_cpu_only(self, monkeypatch):
        class _MockTorch:
            class cuda:
                @staticmethod
                def is_available():
                    return False

        monkeypatch.setattr(config, "torch", _MockTorch)
        from quant import build_max_memory
        mm = build_max_memory()
        assert 0 not in mm
        assert "cpu" in mm


class TestExtractTextFromPipelineResult:
    """Test the pipeline result normalizer."""

    def test_string_passthrough(self):
        from loader import extract_text_from_pipeline_result
        assert extract_text_from_pipeline_result("hello") == "hello"

    def test_list_with_generated_text(self):
        from loader import extract_text_from_pipeline_result
        result = [{"generated_text": "the answer"}]
        assert extract_text_from_pipeline_result(result) == "the answer"

    def test_list_with_chat_messages(self):
        from loader import extract_text_from_pipeline_result
        result = [{
            "generated_text": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello there"},
            ]
        }]
        assert extract_text_from_pipeline_result(result) == "hello there"

    def test_nested_dict(self):
        from loader import extract_text_from_pipeline_result
        assert extract_text_from_pipeline_result({"text": "x"}) == "x"

    def test_unrecognized_falls_back_to_str(self):
        from loader import extract_text_from_pipeline_result
        out = extract_text_from_pipeline_result(42)
        assert out == "42"


class TestShouldQuantize:
    """Issue #5 groundwork: quant-mode decision surface for the transformers fallback."""

    def test_auto_quantizes_large_model(self, monkeypatch):
        monkeypatch.setattr(config, "Q4_THRESHOLD_BYTES", 20 * 10**9)
        from quant import should_quantize
        assert should_quantize("auto", None, True, 0, 40 * 10**9) is True

    def test_auto_keeps_small_model_fp16(self, monkeypatch):
        monkeypatch.setattr(config, "Q4_THRESHOLD_BYTES", 20 * 10**9)
        from quant import should_quantize
        assert should_quantize("auto", None, True, 0, 2 * 10**9) is False

    def test_auto_requires_bitsandbytes(self, monkeypatch):
        monkeypatch.setattr(config, "Q4_THRESHOLD_BYTES", 20 * 10**9)
        from quant import should_quantize
        assert should_quantize("auto", None, False, 0, 40 * 10**9) is False

    def test_auto_no_cuda_cannot_quantize(self, monkeypatch):
        monkeypatch.setattr(config, "Q4_THRESHOLD_BYTES", 20 * 10**9)
        from quant import should_quantize
        assert should_quantize("auto", None, True, -1, 40 * 10**9) is False

    def test_force_nf4_always_true(self):
        from quant import should_quantize
        assert should_quantize("nf4", None, False, -1, None) is True

    def test_force_fp16_never_quantizes(self):
        from quant import should_quantize
        assert should_quantize("fp16", None, True, 0, 100 * 10**9) is False

    def test_exl2_falls_back_to_auto(self, monkeypatch):
        """EXL2 engine not bundled -> auto decision (non-breaking integration point)."""
        monkeypatch.setattr(config, "Q4_THRESHOLD_BYTES", 20 * 10**9)
        from quant import should_quantize
        assert should_quantize("exl2", None, True, 0, 40 * 10**9) is True
        assert should_quantize("awq", None, True, 0, 2 * 10**9) is False

    def test_preferred_quant_overrides_auto(self, monkeypatch):
        monkeypatch.setattr(config, "Q4_THRESHOLD_BYTES", 20 * 10**9)
        from quant import should_quantize
        assert should_quantize("auto", True, True, 0, 2 * 10**9) is True
        assert should_quantize("auto", False, True, 0, 40 * 10**9) is False


def test_glm_gguf_conversion_is_cached_and_qwen_path_is_unchanged(tmp_path, monkeypatch):
    import glm_gguf_compat
    from loader import _prepare_gguf_compat_path

    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    source = tmp_path / "sha256-glm-model"
    source.write_bytes(b"original Ollama blob")
    calls = []

    def fake_convert(source_path, destination_path):
        calls.append((source_path, destination_path))
        with open(destination_path, "wb") as converted:
            converted.write(b"converted GGUF")

    monkeypatch.setattr(glm_gguf_compat, "convert_glm_ollama_gguf", fake_convert)
    converted_path = _prepare_gguf_compat_path("glm-4.7-flash:latest", str(source))

    assert converted_path.endswith("sha256-glm-model.deepseek2.gguf")
    assert open(converted_path, "rb").read() == b"converted GGUF"
    assert source.read_bytes() == b"original Ollama blob"
    assert len(calls) == 1
    assert _prepare_gguf_compat_path("glm-4.7-flash:latest", str(source)) == converted_path
    assert _prepare_gguf_compat_path("Qwen3.8-Whittle-MoE", "/models/qwen.gguf") == "/models/qwen.gguf"
    assert len(calls) == 1


class TestKvCacheDtypeKwargs:
    """Issue #2/#5 groundwork: opt-in quantized KV-cache plumbing."""

    def test_empty_when_unset(self, monkeypatch):
        monkeypatch.setattr(config, "KV_CACHE_DTYPE", "")
        from quant import kv_cache_dtype_kwargs
        assert kv_cache_dtype_kwargs() == {}

    def test_passthrough_when_set(self, monkeypatch):
        monkeypatch.setattr(config, "KV_CACHE_DTYPE", "int8")
        from quant import kv_cache_dtype_kwargs
        assert kv_cache_dtype_kwargs() == {"kv_cache_dtype": "int8"}

    def test_float8(self, monkeypatch):
        monkeypatch.setattr(config, "KV_CACHE_DTYPE", "float8")
        from quant import kv_cache_dtype_kwargs
        assert kv_cache_dtype_kwargs() == {"kv_cache_dtype": "float8"}
