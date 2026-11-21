"""
Sibling-server orchestration endpoints (Level 2 & 3).

Routes image-generation and voice/TTS requests to the dedicated sibling servers
(Open Fantasia :8765, Olly Voice :8766) and exposes a setup/status helper so the
UI can show install instructions when a sibling is not running.

Sibling contracts (confirmed against the running services):
- Open Fantasia  POST /generate — JSON body -> raw image bytes (image/png)
- Olly Voice    POST /tts      — multipart/form-data (text=...) -> wav bytes
"""

from typing import Any, Dict

import asyncio

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
import base64
import config
from scene3d import save_glb
from schemas import ImageTo3DResponse, TextTo3DResponse

from classify import check_services
from siblings import (
    SIBLING_INSTALL,
    SiblingUnavailable,
    SiblingResponseError,
    proxy_binary,
    proxy_multipart,
    proxy_image_3d,
    sibling_unavailable_detail,
    get_sibling_config,
)

router = APIRouter(tags=["siblings"])


class ImageGenerationOptions(BaseModel):
    """Optional image-generation settings for a text-to-3D request."""

    model: str | None = Field(default=None, description="Open Fantasia model alias or ID; omit to use its configured default.")
    width: int | None = Field(default=None, ge=1, description="Image width in pixels; subject to the image service's limit.")
    height: int | None = Field(default=None, ge=1, description="Image height in pixels; subject to the image service's limit.")
    steps: int | None = Field(default=None, ge=1, description="Image inference steps; subject to the image service's limit.")
    guidance: float | None = Field(default=None, ge=0, description="Image generation guidance scale.")
    seed: int | None = Field(default=None, description="Image generation seed.")


class TextTo3DRequest(BaseModel):
    """Text prompt and optional settings for the intermediate image."""

    model_config = {"json_schema_extra": {"examples": [{
        "prompt": "A red teapot on a plain background",
        "image_options": {"model": "stabilityai/sd-turbo", "steps": 4,
                          "guidance": 0, "width": 512, "height": 512},
    }]}}

    prompt: str = Field(min_length=1, max_length=2000, examples=["A red teapot on a plain background"])
    image_options: ImageGenerationOptions = Field(default_factory=ImageGenerationOptions)


async def _convert_image_to_3d(image: bytes, content_type: str) -> dict:
    """Convert and persist an image using the configured 3D sibling."""
    try:
        glb = await asyncio.to_thread(proxy_image_3d, config.THREED_SERVER_URL.rstrip("/") + "/generate",
                                      image, content_type)
    except SiblingResponseError as exc:
        config.log.warning("Image-to-3D service returned %s: %s", exc.status, exc.detail)
        status = exc.status if 400 <= exc.status < 500 else 502
        raise HTTPException(status_code=status, detail=exc.detail) from exc
    except SiblingUnavailable as exc:
        config.log.warning("Image-to-3D service failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Image-to-3D service unavailable or failed: {exc}") from exc
    try:
        asset_id = await asyncio.to_thread(save_glb, glb)
    except OSError as exc:
        config.log.exception("Could not save image-to-3D output")
        raise HTTPException(status_code=500, detail="Could not save generated 3D asset.") from exc
    return {"model": "stabilityai/TripoSR", "assets": [{
        "type": "model", "format": "glb", "mime_type": "model/gltf-binary",
        "encoding": "base64", "id": asset_id, "data": base64.b64encode(glb).decode("ascii"),
    }]}


@router.post(
    "/image-to-3d",
    summary="Convert an image to a 3D GLB",
    description=(
        "Send raw PNG, JPEG, or WebP bytes (not multipart or base64) with the matching "
        "Content-Type. Images are limited to 8 MiB and 16 megapixels. The local TripoSR "
        "sibling must be running with an explicitly pulled model. The response includes "
        "one base64 GLB and its persisted asset ID."
    ),
    openapi_extra={"requestBody": {
        "required": True,
        "content": {media: {"schema": {"type": "string", "format": "binary"}}
                    for media in ("image/png", "image/jpeg", "image/webp")},
    }},
    responses={
        200: {"model": ImageTo3DResponse, "description": "Persisted GLB asset."},
        400: {"description": "Empty, invalid, or unsupported image content."},
        409: {"description": "The 3D service is busy."},
        413: {"description": "Image exceeds the size limit."},
        415: {"description": "Unsupported image Content-Type."},
        500: {"description": "Could not persist the GLB."},
        502: {"description": "The 3D service returned an error."},
        503: {"description": "The 3D service is unavailable."},
    },
)
async def image_to_3d(request: Request):
    """Proxy a bounded image to the local 3D service and persist its GLB."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(status_code=415, detail="Use a PNG, JPEG, or WebP image.")
    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > 8 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image exceeds the 8 MiB limit.")
    if not chunks:
        raise HTTPException(status_code=400, detail="Image is empty.")
    return await _convert_image_to_3d(bytes(chunks), content_type)


@router.post(
    "/text-to-3d",
    summary="Generate an image and convert it to a 3D GLB",
    description=(
        "Generate one image through Open Fantasia, then convert it with the local TripoSR "
        "service. The JSON response contains the intermediate base64 image and a persisted "
        "base64 GLB. Prompt enhancement is disabled. Both sibling services must be running; "
        "model downloads remain explicit."
    ),
    responses={
        200: {"model": TextTo3DResponse, "description": "Intermediate image and persisted GLB."},
        400: {"description": "Blank prompt or invalid image-generation request."},
        409: {"description": "The 3D service is busy."},
        500: {"description": "Could not persist the GLB."},
        502: {"description": "A sibling returned an error or invalid output."},
        503: {"description": "A sibling service is unavailable."},
    },
)
async def text_to_3d(request: TextTo3DRequest):
    """Generate one intermediate image, then return it and a persisted GLB."""
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt must not be blank.")
    payload = {"prompt": request.prompt, "count": 1, "enhance": False,
               **request.image_options.model_dump(exclude_none=True)}
    try:
        image_response = await generate_image(payload)
    except HTTPException as exc:
        raise HTTPException(status_code=exc.status_code, detail=f"Image generation failed: {exc.detail}") from exc
    media_type = image_response.media_type.split(";", 1)[0].lower()
    if media_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(status_code=502, detail="Image service returned an unsupported image type.")
    image = image_response.body
    if not image or len(image) > 8 * 1024 * 1024:
        raise HTTPException(status_code=502, detail="Image service returned an empty or oversized image.")
    try:
        result = await _convert_image_to_3d(image, media_type)
    except HTTPException as exc:
        raise HTTPException(status_code=exc.status_code, detail=f"3D conversion failed: {exc.detail}") from exc
    result["image"] = {"mime_type": media_type, "encoding": "base64",
                       "data": base64.b64encode(image).decode("ascii")}
    return result


@router.post(
    "/generate",
    summary="Generate an image via Open Fantasia",
    description=(
        "Routes an image-generation request to the Open Fantasia sibling server "
        "(:8765). The JSON body is forwarded as-is. Returns the raw image bytes "
        "(image/png) with the `X-Saved-Paths` header. Returns 503 with install "
        "instructions when Open Fantasia is not running."
    ),
    responses={
        200: {"description": "Image generated by Open Fantasia (raw bytes)."},
        503: {"description": "Open Fantasia not running — install prompt."},
    },
)
async def generate_image(payload: Dict[str, Any]):
    cfg = get_sibling_config("imagegen")
    if not cfg:
        raise HTTPException(status_code=400, detail="Unknown imagegen service.")
    url = cfg["url"].rstrip("/") + "/generate"
    try:
        body, headers = await asyncio.to_thread(proxy_binary, url, payload)
    except SiblingResponseError as e:
        config.log.warning("Image service returned %s: %s", e.status, e.detail)
        raise HTTPException(status_code=e.status if 400 <= e.status < 500 else 502,
                            detail=f"Image service error: {e.detail}") from e
    except SiblingUnavailable as e:
        detail = sibling_unavailable_detail(cfg["service"], cfg["url"], cfg["install"])
        raise HTTPException(status_code=503, detail=detail) from e

    media_type = headers.get("content-type", "image/png")
    saved = headers.get("x-saved-paths")
    resp = Response(content=body, media_type=media_type)
    if saved:
        resp.headers["X-Saved-Paths"] = saved
    return resp


@router.post(
    "/tts",
    summary="Synthesize speech via Olly Voice",
    description=(
        "Routes a text-to-speech request to the Olly Voice sibling server (:8766). "
        "The JSON body's `text` field is sent as multipart/form-data; the sibling's "
        "wav stream is returned as raw bytes. Returns 503 with install instructions "
        "when Olly Voice is not running."
    ),
    responses={
        200: {"description": "Speech synthesized by Olly Voice (wav bytes)."},
        503: {"description": "Olly Voice not running — install prompt."},
    },
)
async def synthesize_speech(payload: Dict[str, Any]):
    cfg = get_sibling_config("voice")
    if not cfg:
        raise HTTPException(status_code=400, detail="Unknown voice service.")
    text = payload.get("text") or payload.get("prompt")
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text' field for TTS.")
    fields: Dict[str, Any] = {"text": text}
    if payload.get("model"):
        fields["model"] = payload["model"]
    url = cfg["url"].rstrip("/") + "/tts"
    try:
        body, headers = await asyncio.to_thread(proxy_multipart, url, fields)
    except SiblingUnavailable as e:
        detail = sibling_unavailable_detail(cfg["service"], cfg["url"], cfg["install"])
        raise HTTPException(status_code=503, detail=detail) from e

    media_type = headers.get("content-type", "audio/wav")
    return Response(content=body, media_type=media_type)


@router.post(
    "/video",
    summary="Generate a video via Open Fantasia",
    description=(
        "Routes a text-to-video request to the Open Fantasia sibling server "
        "(:8765, /video endpoint). The JSON body is forwarded as-is. Returns the "
        "raw MP4 bytes (video/mp4) with the `X-Saved-Paths` header. Returns 503 "
        "with install instructions when Open Fantasia is not running."
    ),
    responses={
        200: {"description": "Video generated by Open Fantasia (raw MP4 bytes)."},
        503: {"description": "Open Fantasia not running — install prompt."},
    },
)
async def generate_video(payload: Dict[str, Any]):
    cfg = get_sibling_config("video")
    if not cfg:
        raise HTTPException(status_code=400, detail="Unknown video service.")
    url = cfg["url"].rstrip("/") + "/video"
    try:
        body, headers = await asyncio.to_thread(proxy_binary, url, payload)
    except SiblingUnavailable as e:
        detail = sibling_unavailable_detail(cfg["service"], cfg["url"], cfg["install"])
        raise HTTPException(status_code=503, detail=detail) from e

    media_type = headers.get("content-type", "video/mp4")
    saved = headers.get("x-saved-paths")
    resp = Response(content=body, media_type=media_type)
    if saved:
        resp.headers["X-Saved-Paths"] = saved
    return resp


@router.get(
    "/services",
    summary="Sibling-server status + install instructions",
    description=(
        "Returns availability and install commands for each sibling server "
        "(Open Fantasia :8765, Olly Voice :8766). Used by the UI to show status "
        "and a setup wizard."
    ),
    tags=["siblings"],
)
async def services():
    result = check_services()
    # Enrich with install instructions
    for modality, info in result.items():
        info["install"] = SIBLING_INSTALL.get(modality, "")
    return result
