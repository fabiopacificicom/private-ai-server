"""Convert a bounded, model-authored scene description into a self-contained GLB."""

import json
import math
import os
import re
import struct
import tempfile
import uuid
from pathlib import Path
from typing import Any


SCENE_PROMPT = """Use the create_3d_scene tool by returning ONLY a JSON object:
{"message":"Short description","objects":[{"shape":"box","position":[0,0,0],"scale":[1,1,1],"rotation":[0,0,0],"color":"#809cff"}]}
Build the requested scene using 1 to 64 objects. Shapes: box, sphere, cylinder.
position, scale and rotation are three numbers; rotation is in radians, scale is positive.
Colors are six-digit hex strings. No markdown, code, external files, or other keys."""


def _vector(value: Any, name: str, positive: bool = False) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain three numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or abs(v) > 100 or not math.isfinite(v) for v in value):
        raise ValueError(f"{name} contains an invalid number")
    if positive and any(v <= 0 for v in value):
        raise ValueError(f"{name} must be positive")
    return [float(v) for v in value]


def parse_scene(text: str) -> dict:
    """Validate untrusted model output without executing any generated code."""
    if len(text) > 100_000:
        raise ValueError("scene output exceeds the size limit")
    text = text.strip()
    if text.startswith("<think>"):
        end = text.find("</think>")
        if end < 0:
            raise ValueError("model returned an unfinished thinking block")
        text = text[end + len("</think>"):].strip()
    try:
        scene = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError("model did not return valid scene JSON") from exc
    if not isinstance(scene, dict) or set(scene) != {"message", "objects"}:
        raise ValueError("scene must contain only message and objects")
    if not isinstance(scene["message"], str) or len(scene["message"]) > 2000:
        raise ValueError("scene message must be a string of at most 2000 characters")
    objects = scene["objects"]
    if not isinstance(objects, list) or not 1 <= len(objects) <= 64:
        raise ValueError("scene must contain 1 to 64 objects")
    normalized = []
    for item in objects:
        if not isinstance(item, dict) or set(item) != {"shape", "position", "scale", "rotation", "color"}:
            raise ValueError("each object must contain shape, position, scale, rotation, and color")
        shape, color = item["shape"], item["color"]
        if shape not in ("box", "sphere", "cylinder"):
            raise ValueError("unsupported object shape")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("color must be a six-digit hex string")
        normalized.append({
            "shape": shape, "color": color.lower(),
            "position": _vector(item["position"], "position"),
            "scale": _vector(item["scale"], "scale", positive=True),
            "rotation": _vector(item["rotation"], "rotation"),
        })
    return {"message": scene["message"], "objects": normalized}


def _geometry(shape: str) -> tuple[list[tuple[float, float, float]], list[int]]:
    if shape == "box":
        vertices = [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, .5, -.5), (-.5, .5, -.5),
                    (-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]
        return vertices, [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
                          1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]
    if shape == "sphere":
        vertices = [(0, .5, 0), (0, -.5, 0), (.5, 0, 0), (0, 0, .5),
                    (-.5, 0, 0), (0, 0, -.5)]
        return vertices, [0, 3, 2, 0, 4, 3, 0, 5, 4, 0, 2, 5,
                          1, 2, 3, 1, 3, 4, 1, 4, 5, 1, 5, 2]
    vertices = [(math.cos(i * math.pi / 8) * .5, y, math.sin(i * math.pi / 8) * .5)
                for y in (-.5, .5) for i in range(16)]
    vertices.extend([(0, -.5, 0), (0, .5, 0)])
    indices = []
    for i in range(16):
        j = (i + 1) % 16
        indices.extend([i, j, 16 + j, i, 16 + j, 16 + i,
                        32, j, i, 33, 16 + i, 16 + j])
    return vertices, indices


def _quaternion(rotation: list[float]) -> list[float]:
    x, y, z = (value / 2 for value in rotation)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    return [sx * cy * cz + cx * sy * sz, cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz, cx * cy * cz - sx * sy * sz]


def build_glb(scene: dict) -> bytes:
    """Encode validated primitives and transforms as a GLB 2.0 asset."""
    binary = bytearray()
    views, accessors, meshes, materials, nodes = [], [], [], [], []
    for item in scene["objects"]:
        vertices, indices = _geometry(item["shape"])
        start = len(binary)
        for vertex in vertices:
            binary.extend(struct.pack("<3f", *vertex))
        views.append({"buffer": 0, "byteOffset": start, "byteLength": len(binary) - start, "target": 34962})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(vertices),
                          "type": "VEC3", "min": [min(v[i] for v in vertices) for i in range(3)],
                          "max": [max(v[i] for v in vertices) for i in range(3)]})
        position = len(accessors) - 1
        start = len(binary)
        binary.extend(struct.pack(f"<{len(indices)}H", *indices))
        views.append({"buffer": 0, "byteOffset": start, "byteLength": len(binary) - start, "target": 34963})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5123,
                          "count": len(indices), "type": "SCALAR"})
        while len(binary) % 4:
            binary.append(0)
        color = item["color"]
        rgba = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)] + [1]
        materials.append({"pbrMetallicRoughness": {"baseColorFactor": rgba, "metallicFactor": 0, "roughnessFactor": .65},
                          "doubleSided": True})
        meshes.append({"primitives": [{"attributes": {"POSITION": position}, "indices": len(accessors) - 1,
                                        "material": len(materials) - 1}]})
        nodes.append({"mesh": len(meshes) - 1, "translation": item["position"], "scale": item["scale"],
                      "rotation": _quaternion(item["rotation"])})
    gltf = {"asset": {"version": "2.0", "generator": "Private AI scene tool"}, "scene": 0,
            "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": materials, "buffers": [{"byteLength": len(binary)}],
            "bufferViews": views, "accessors": accessors}
    encoded = json.dumps(gltf, separators=(",", ":"), allow_nan=False).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    length = 12 + 8 + len(encoded) + 8 + len(binary)
    return (struct.pack("<4sII", b"glTF", 2, length) + struct.pack("<I4s", len(encoded), b"JSON") +
            encoded + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def scene_storage_dir() -> Path:
    """Return a per-user data directory shared by desktop and server launches."""
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "PrivateAI" / "3D"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "private-ai" / "3d"


def save_glb(glb: bytes) -> str:
    """Persist a generated asset atomically and return its opaque filename."""
    directory = scene_storage_dir()
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.glb"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(glb)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, directory / name)
        return name
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
