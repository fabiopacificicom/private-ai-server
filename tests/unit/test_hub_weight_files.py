"""Tests for hub weight-file listing and quant label extraction."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from routes.models import _gguf_quant_label, _hub_weight_files, _repo_format_from_tags


def _sib(name, size):
    return SimpleNamespace(rfilename=name, size=size)


def test_gguf_quant_label_extracts_common_tokens():
    assert _gguf_quant_label("Qwen3-30B-A3B-Instruct-UD-Q2_K_XL.gguf") == "UD-Q2_K_XL"
    assert _gguf_quant_label("model-Q4_K_M.gguf") == "Q4_K_M"
    assert _gguf_quant_label("model.Q5_K_S.gguf") == "Q5_K_S"
    assert _gguf_quant_label("llama-3-8b-IQ3_XXS.gguf") == "IQ3_XXS"
    assert _gguf_quant_label("big-model-Q8_0.gguf") == "Q8_0"


def test_gguf_quant_label_falls_back_to_precision_keywords():
    assert _gguf_quant_label("mistral-fp16.gguf") == "FP16"
    assert _gguf_quant_label("weights-bf16.gguf") == "BF16"


def test_gguf_quant_label_none_for_unrecognised_names():
    assert _gguf_quant_label("some-random-file.gguf") is None


def test_repo_format_from_tags():
    assert _repo_format_from_tags(["gguf", "llama.cpp"]) == "gguf"
    assert _repo_format_from_tags(["transformers"]) == "safetensors"
    assert _repo_format_from_tags(["region:us"]) is None


def test_hub_weight_files_groups_safetensors_and_lists_gguf():
    info = SimpleNamespace(siblings=[
        _sib("model-00001-of-00003.safetensors", 1000),
        _sib("model-00002-of-00003.safetensors", 1000),
        _sib("model-00003-of-00003.safetensors", 1000),
        _sib("quant/model-Q8_0.gguf", 500),
        _sib("quant/model-Q4_K_M.gguf", 300),
        _sib("README.md", 10),
    ])
    files = _hub_weight_files(info)
    st = [f for f in files if f["kind"] == "safetensors"]
    gguf = [f for f in files if f["kind"] == "gguf"]
    assert len(st) == 1
    assert st[0]["shard_count"] == 3
    assert st[0]["size_bytes"] == 3000
    assert st[0]["backend"] == "transformers"
    # GGUF entries sorted by size desc.
    assert [g["rfilename"] for g in gguf] == ["quant/model-Q8_0.gguf", "quant/model-Q4_K_M.gguf"]
    assert gguf[0]["quant"] == "Q8_0"
    assert all(g["backend"] == "gguf" for g in gguf)
    # Non-weight files are excluded.
    assert not any(f["rfilename"] == "README.md" for f in files)


def test_hub_weight_files_handles_empty_repo():
    assert _hub_weight_files(SimpleNamespace(siblings=[])) == []
    assert _hub_weight_files(SimpleNamespace(siblings=None)) == []