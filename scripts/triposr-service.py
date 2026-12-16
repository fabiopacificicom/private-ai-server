"""Loopback-only TripoSR image-to-GLB service using an explicitly pulled model."""

import argparse
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from logging.handlers import RotatingFileHandler
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_GLB_BYTES = 50 * 1024 * 1024
_inference_lock = threading.Lock()
log = logging.getLogger("triposr-service")


def prepare_image(data: bytes, path: Path) -> None:
    """Composite transparency onto gray and frame the subject for TripoSR."""
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.width * original.height > MAX_PIXELS:
                raise ValueError("Image exceeds the 16 megapixel limit.")
            image = ImageOps.exif_transpose(original).convert("RGBA")
            alpha = image.getchannel("A")
            bounds = alpha.getbbox()
            if bounds is None:
                raise ValueError("Image is fully transparent.")
            if alpha.getextrema()[0] < 255:
                image = image.crop(bounds)
            image.thumbnail((435, 435), Image.Resampling.LANCZOS)
            background = Image.new("RGBA", (512, 512), (128, 128, 128, 255))
            background.alpha_composite(image, ((512 - image.width) // 2, (512 - image.height) // 2))
            background.convert("RGB").save(path, "PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image.") from exc


def generate(data: bytes, source: Path, model: Path, python: str) -> bytes:
    """Run the pinned local TripoSR checkout in an offline child process."""
    with tempfile.TemporaryDirectory(prefix="private-ai-3d-") as directory:
        root = Path(directory)
        image_path = root / "input.png"
        prepare_image(data, image_path)
        output = root / "output"
        (output / "0").mkdir(parents=True)
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        command = [
            python, str(source / "run.py"), str(image_path), "--pretrained-model-name-or-path",
            str(model), "--no-remove-bg", "--mc-resolution", "128", "--model-save-format",
            "glb", "--output-dir", str(output),
        ]
        completed = subprocess.run(command, cwd=source, env=env, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, timeout=300, check=False)
        if completed.returncode:
            detail = completed.stderr.decode("utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"TripoSR failed: {detail}")
        file = output / "0" / "mesh.glb"
        if not file.is_file() or file.stat().st_size > MAX_GLB_BYTES:
            raise RuntimeError("TripoSR did not produce a GLB within the size limit.")
        data = file.read_bytes()
        if len(data) < 20 or data[:4] != b"glTF":
            raise RuntimeError("TripoSR produced an invalid GLB.")
        return data


def make_handler(source: Path, model: Path, python: str):
    """Create the local HTTP handler with fixed runtime paths."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            log.info("%s - %s", self.address_string(), format % args)

        def _json(self, status: int, detail: str, busy: bool | None = None) -> None:
            response = {"detail": detail}
            if busy is not None:
                response["busy"] = busy
            payload = json.dumps(response).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._json(404, "Not found.")
                return
            self._json(200, "ready", _inference_lock.locked())

        def do_POST(self) -> None:
            if self.path != "/generate":
                self._json(404, "Not found.")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, "Invalid Content-Length.")
                return
            if length <= 0 or length > MAX_IMAGE_BYTES:
                self._json(413, "Image must be between 1 byte and 8 MiB.")
                return
            if not _inference_lock.acquire(blocking=False):
                self._json(409, "TripoSR is already processing an image.")
                return
            try:
                data = self.rfile.read(length)
                if len(data) != length:
                    self._json(400, "Incomplete image.")
                    return
                try:
                    glb = generate(data, source, model, python)
                except ValueError as exc:
                    self._json(400, str(exc))
                    return
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    self.log_error("TripoSR generation failed: %s", exc)
                    self._json(500, "TripoSR generation failed; inspect the service log.")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "model/gltf-binary")
                self.send_header("Content-Length", str(len(glb)))
                self.end_headers()
                self.wfile.write(glb)
            finally:
                _inference_lock.release()

    return Handler


def main() -> None:
    """Start a loopback service with explicit local source and model paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--log-file", type=Path, required=True)
    args = parser.parse_args()
    source, model = args.source.resolve(), args.model.resolve()
    if not (source / "run.py").is_file() or not (model / "config.yaml").is_file() or not (model / "model.ckpt").is_file():
        parser.error("Provide a TripoSR source checkout and an explicitly pulled model snapshot.")
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(args.log_file, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    print(f"TripoSR service listening on 127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(source, model, sys.executable)).serve_forever()


if __name__ == "__main__":
    main()
