"""Validation and GLB generation for model-authored scenes."""

import json
import struct

import pytest

from scene3d import build_glb, parse_scene


def _scene():
    return {"message": "A block", "objects": [
        {"shape": "box", "position": [0, 0, 0], "scale": [1, 2, 1],
         "rotation": [0, 0, 0], "color": "#809cff"}
    ]}


def test_scene_is_encoded_as_self_contained_glb():
    data = build_glb(parse_scene(json.dumps(_scene())))
    magic, version, length = struct.unpack_from("<4sII", data)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    chunk_length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + chunk_length])
    assert gltf["nodes"][0]["scale"] == [1, 2, 1]
    assert "uri" not in gltf["buffers"][0]
    assert gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"] == 0


def test_scene_accepts_complete_qwen_thinking_prefix_only():
    assert parse_scene("<think>\n</think>\n" + json.dumps(_scene()))["message"] == "A block"
    with pytest.raises(ValueError):
        parse_scene("<think>unfinished " + json.dumps(_scene()))


@pytest.mark.parametrize("change", ["shape", "nan", "scale", "extra", "too_many"])
def test_invalid_scene_is_rejected(change):
    scene = _scene()
    obj = scene["objects"][0]
    if change == "shape":
        obj["shape"] = "script"
    elif change == "nan":
        obj["position"] = [float("nan"), 0, 0]
    elif change == "scale":
        obj["scale"] = [0, 1, 1]
    elif change == "extra":
        obj["url"] = "https://example.com"
    else:
        scene["objects"] = scene["objects"] * 65
    with pytest.raises(ValueError):
        parse_scene(json.dumps(scene))
