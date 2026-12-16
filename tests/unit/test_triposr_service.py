"""Tests for local image-to-3D input preparation."""

import importlib.util
import io
import json
import threading
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

path = Path(__file__).resolve().parents[2] / "scripts" / "triposr-service.py"
spec = importlib.util.spec_from_file_location("triposr_service", path)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_transparent_image_is_composited_and_centered(tmp_path):
    image = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    for x in range(10, 30):
        for y in range(5, 35):
            image.putpixel((x, y), (255, 0, 0, 255))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    output = tmp_path / "input.png"
    module.prepare_image(buffer.getvalue(), output)
    with Image.open(output) as prepared:
        assert prepared.size == (512, 512)
        assert prepared.mode == "RGB"
        assert prepared.getpixel((0, 0)) == (128, 128, 128)
        assert prepared.getpixel((256, 256)) == (255, 0, 0)


def test_invalid_image_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Invalid"):
        module.prepare_image(b"not an image", tmp_path / "input.png")


def test_health_reports_active_generation(tmp_path):
    server = module.ThreadingHTTPServer(
        ("127.0.0.1", 0), module.make_handler(tmp_path, tmp_path, "python"))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            assert json.load(response)["busy"] is False
        module._inference_lock.acquire()
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                assert json.load(response)["busy"] is True
        finally:
            module._inference_lock.release()
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
