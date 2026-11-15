"""Regression tests for the Ollama GLM GGUF compatibility conversion."""

import struct

import pytest

from glm_gguf_compat import convert_glm_ollama_gguf


def _string(data):
    return struct.pack("<Q", len(data)) + data


def _field(key, kind, value):
    return _string(key.encode()) + struct.pack("<I", kind) + value


def _model(architecture=b"glm4moelite"):
    fields = [
        _field("general.architecture", 8, _string(architecture)),
        _field("glm4moelite.attention.head_count_kv", 4, struct.pack("<I", 20)),
        _field("glm4moelite.attention.key_length", 4, struct.pack("<I", 256)),
        _field("glm4moelite.attention.key_length_mla", 4, struct.pack("<I", 576)),
        _field("glm4moelite.attention.value_length", 4, struct.pack("<I", 256)),
        _field("glm4moelite.attention.value_length_mla", 4, struct.pack("<I", 512)),
        _field("tokenizer.ggml.eos_token_ids", 9, struct.pack("<IQiii", 5, 3, 154820, 154827, 154829)),
        _field("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _string(b"a") + _string(b"b")),
    ]
    tensor = _string(b"weight") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<IQ", 0, 0)
    metadata = struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields)) + b"".join(fields) + tensor
    return metadata + b"\0" * (-len(metadata) % 32) + b"DATA"


def test_converts_metadata_and_preserves_input_and_tensor(tmp_path):
    source, output = tmp_path / "ollama.gguf", tmp_path / "llama.gguf"
    original = _model()
    source.write_bytes(original)
    convert_glm_ollama_gguf(source, output)
    result = output.read_bytes()
    assert source.read_bytes() == original
    assert _field("general.architecture", 8, _string(b"deepseek2")) in result
    assert _field("deepseek2.attention.head_count_kv", 4, struct.pack("<I", 1)) in result
    assert _field("deepseek2.attention.key_length", 4, struct.pack("<I", 576)) in result
    assert _field("deepseek2.attention.key_length_mla", 4, struct.pack("<I", 256)) in result
    assert _field("deepseek2.attention.value_length", 4, struct.pack("<I", 512)) in result
    assert _field("deepseek2.attention.value_length_mla", 4, struct.pack("<I", 256)) in result
    assert _field("tokenizer.ggml.eot_token_id", 4, struct.pack("<I", 154827)) in result
    assert _field("tokenizer.ggml.eom_token_id", 4, struct.pack("<I", 154829)) in result
    assert _field("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _string(b"a") + _string(b"b")) in result
    assert result.endswith(b"DATA")
    assert (len(result) - 4) % 32 == 0


def test_refuses_to_overwrite_and_rejects_other_architecture(tmp_path):
    source, output = tmp_path / "source.gguf", tmp_path / "output.gguf"
    source.write_bytes(_model())
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        convert_glm_ollama_gguf(source, output)
    assert output.read_bytes() == b"keep"
    source.write_bytes(_model(b"other"))
    with pytest.raises(ValueError, match="Not an Ollama"):
        convert_glm_ollama_gguf(source, tmp_path / "new.gguf")


def test_rejects_truncated_file_without_creating_output(tmp_path):
    source, output = tmp_path / "source.gguf", tmp_path / "output.gguf"
    source.write_bytes(_model()[:50])
    with pytest.raises(ValueError, match="Truncated"):
        convert_glm_ollama_gguf(source, output)
    assert not output.exists()
