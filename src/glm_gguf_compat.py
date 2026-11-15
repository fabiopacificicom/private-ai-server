"""Translate Ollama GLM-4.7 Flash GGUF metadata for llama.cpp.

Tensor data is copied unchanged; the input file is never modified. The llama.cpp
DeepSeek2 implementation supports the GLM-4.7 Flash model, but Ollama encodes its
architecture name and MLA head lengths differently.
"""

from __future__ import annotations

import os
import shutil
import struct
from pathlib import Path


_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
                 7: 1, 10: 8, 11: 8, 12: 8}
_MAX_FIELD_SIZE = 64 * 1024 * 1024


def _read_exact(handle, size: int) -> bytes:
    if size < 0 or size > _MAX_FIELD_SIZE:
        raise ValueError(f"Invalid GGUF field size: {size}")
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("Truncated GGUF metadata")
    return data


def _u64(handle) -> int:
    return struct.unpack("<Q", _read_exact(handle, 8))[0]


def _string(handle) -> bytes:
    length_bytes = _read_exact(handle, 8)
    length = struct.unpack("<Q", length_bytes)[0]
    return length_bytes + _read_exact(handle, length)


def _encode_string(value: bytes) -> bytes:
    return struct.pack("<Q", len(value)) + value


def _value(handle, kind: int) -> bytes:
    if kind in _SCALAR_SIZES:
        return _read_exact(handle, _SCALAR_SIZES[kind])
    if kind == 8:
        return _string(handle)
    if kind == 9:
        header = _read_exact(handle, 12)
        subtype, count = struct.unpack("<IQ", header)
        if count > 10_000_000 or subtype == 9:
            raise ValueError("Unsupported GGUF array")
        if subtype in _SCALAR_SIZES:
            return header + _read_exact(handle, count * _SCALAR_SIZES[subtype])
        if subtype == 8:
            return header + b"".join(_string(handle) for _ in range(count))
    raise ValueError(f"Unsupported GGUF field type: {kind}")


def convert_glm_ollama_gguf(source: str | Path, destination: str | Path) -> None:
    """Copy an Ollama GLM GGUF with llama.cpp-compatible metadata.

    Destination must not exist. A failed conversion removes only its own partial
    output. This function intentionally supports GGUF v3 little-endian only.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    with source.open("rb") as src:
        header = _read_exact(src, 24)
        magic, version, tensor_count, metadata_count = struct.unpack("<4sIQQ", header)
        if magic != b"GGUF" or version != 3 or tensor_count > 100_000 or metadata_count > 100_000:
            raise ValueError("Expected a little-endian GGUF v3 file")
        fields = []
        for _ in range(metadata_count):
            key = _string(src)[8:].decode("utf-8")
            kind_bytes = _read_exact(src, 4)
            kind = struct.unpack("<I", kind_bytes)[0]
            fields.append((key, kind_bytes, _value(src, kind)))
        metadata_end = src.tell()
        for _ in range(tensor_count):
            _string(src)
            dimensions = struct.unpack("<I", _read_exact(src, 4))[0]
            if dimensions > 8:
                raise ValueError("Invalid GGUF tensor dimensions")
            _read_exact(src, dimensions * 8 + 12)
        tensor_end = src.tell()
        values = {key: value for key, _, value in fields}
        arch = values.get("general.architecture")
        if arch != _encode_string(b"glm4moelite"):
            raise ValueError("Not an Ollama glm4moelite GGUF")
        eos_ids = values.get("tokenizer.ggml.eos_token_ids", b"")
        if len(eos_ids) != 24 or struct.unpack("<IQ", eos_ids[:12]) != (5, 3):
            raise ValueError("Missing GLM end-of-turn token IDs")
        _, eot_id, eom_id = struct.unpack("<iii", eos_ids[12:])
        if eot_id < 0 or eom_id < 0 or any(
            key in values for key in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id")
        ):
            raise ValueError("Invalid or conflicting GLM end-of-turn token IDs")
        prefix = "glm4moelite."
        head_keys = ("attention.key_length", "attention.key_length_mla",
                     "attention.value_length", "attention.value_length_mla")
        if any(prefix + key not in values or len(values[prefix + key]) != 4 for key in head_keys):
            raise ValueError("Missing GLM MLA head lengths")
        alignment_raw = values.get("general.alignment", struct.pack("<I", 32))
        if len(alignment_raw) != 4:
            raise ValueError("Invalid GGUF alignment")
        alignment = struct.unpack("<I", alignment_raw)[0]
        if not alignment or alignment > 4096 or alignment & (alignment - 1):
            raise ValueError("Invalid GGUF alignment")
        original_data = (tensor_end + alignment - 1) & ~(alignment - 1)
        mapping = {head_keys[0]: head_keys[1], head_keys[1]: head_keys[0],
                   head_keys[2]: head_keys[3], head_keys[3]: head_keys[2]}
        try:
            with destination.open("xb") as dst:
                dst.write(struct.pack("<4sIQQ", magic, version, tensor_count, metadata_count + 2))
                for key, kind_bytes, value in fields:
                    if key == "general.architecture":
                        value = _encode_string(b"deepseek2")
                    elif key.startswith(prefix):
                        suffix = key[len(prefix):]
                        value = values[prefix + mapping[suffix]] if suffix in mapping else value
                        if suffix == "attention.head_count_kv":
                            value = struct.pack("<I", 1)
                        key = "deepseek2." + suffix
                    dst.write(_encode_string(key.encode("utf-8")))
                    dst.write(kind_bytes)
                    dst.write(value)
                for key, token_id in (("tokenizer.ggml.eot_token_id", eot_id),
                                      ("tokenizer.ggml.eom_token_id", eom_id)):
                    dst.write(_encode_string(key.encode("utf-8")))
                    dst.write(struct.pack("<II", 4, token_id))
                src.seek(metadata_end)
                dst.write(_read_exact(src, tensor_end - metadata_end))
                dst.write(b"\0" * ((-dst.tell()) % alignment))
                src.seek(original_data)
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        except FileExistsError:
            raise
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
