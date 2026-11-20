"""Authentication and streaming-safe request usage recording."""

import json
import time
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse

import config
from auth import get_auth_store


class AuthMiddleware:
    """Protect admin routes, optionally require keys, and record request metadata."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        path = request.url.path
        store = get_auth_store()
        token = request.cookies.get("pai_session", "")
        admin = bool(token and store.valid_session(token))
        authorization = request.headers.get("authorization", "")
        client = None
        if authorization:
            scheme, _, key = authorization.partition(" ")
            client = store.find_key(key) if scheme.lower() == "bearer" and key else None
            if client is None:
                await JSONResponse({"detail": "Invalid API key"}, status_code=401)(scope, receive, send)
                return

        admin_path = (path == "/settings" or path == "/status" or path.startswith("/monitor/")
                      or path.startswith("/network/")
                      or path.startswith("/debug/") or path.startswith("/auth/keys")
                      or path.startswith("/auth/enforcement") or path == "/auth/requests"
                      or path == "/auth/logout")
        public = path == "/" or path.startswith("/static/") or path in ("/auth/session", "/auth/login")
        if admin_path and not admin:
            await JSONResponse({"detail": "Administrator login required"}, status_code=401)(scope, receive, send)
            return
        if not public and not admin_path and store.enforcement() and not (admin or client):
            await JSONResponse({"detail": "API key required"}, status_code=401)(scope, receive, send)
            return

        if request.method not in ("GET", "HEAD", "OPTIONS") and (admin_path or path == "/auth/login"):
            origin = request.headers.get("origin", "")
            parsed = urlsplit(origin)
            if (request.headers.get("x-requested-with") != "PrivateAI"
                    or parsed.scheme != request.url.scheme
                    or parsed.netloc.lower() != request.url.netloc.lower()):
                await JSONResponse({"detail": "Same-origin administrator request required"}, status_code=403)(scope, receive, send)
                return

        started = time.monotonic()
        status = 500
        request_body = bytearray()
        response_body = bytearray()
        model = None
        input_tokens = output_tokens = None
        inference = path in ("/chat", "/chat/multimodal", "/api/chat", "/v1/chat/completions")

        def capture_usage(value):
            nonlocal model, input_tokens, output_tokens
            if not isinstance(value, dict):
                return
            if isinstance(value.get("model"), str):
                model = value["model"]
            usage = value.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            # The OpenAI-compatible route emits zero placeholders when usage is unavailable.
            if (path == "/v1/chat/completions" and usage.get("prompt_tokens") == 0
                    and usage.get("completion_tokens") == 0):
                return
            for source, target in ((usage.get("prompt_tokens", value.get("prompt_eval_count")), "input"),
                                   (usage.get("completion_tokens", value.get("eval_count")), "output")):
                if isinstance(source, int) and not isinstance(source, bool) and source >= 0:
                    if target == "input":
                        input_tokens = source
                    else:
                        output_tokens = source

        def parse_record(raw):
            raw = raw.strip()
            if raw.startswith(b"data:"):
                raw = raw[5:].strip()
            if not raw or raw == b"[DONE]":
                return
            try:
                capture_usage(json.loads(raw))
            except (ValueError, UnicodeDecodeError):
                pass

        async def wrapped_receive():
            nonlocal model
            message = await receive()
            if inference and message["type"] == "http.request":
                chunk = message.get("body", b"")
                if len(request_body) + len(chunk) <= 1024 * 1024:
                    request_body.extend(chunk)
                    if not message.get("more_body", False):
                        try:
                            body = json.loads(request_body)
                            if isinstance(body, dict) and isinstance(body.get("model"), str):
                                model = body["model"]
                        except (ValueError, UnicodeDecodeError):
                            pass
                else:
                    request_body.clear()
            return message

        async def wrapped_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif inference and message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                if len(response_body) + len(chunk) <= 1024 * 1024:
                    response_body.extend(chunk)
                    while b"\n" in response_body:
                        line, _, rest = response_body.partition(b"\n")
                        response_body[:] = rest
                        parse_record(line)
                    if not message.get("more_body", False):
                        parse_record(response_body)
                else:
                    response_body.clear()
            await send(message)

        try:
            await self.app(scope, wrapped_receive, wrapped_send)
        finally:
            if not public and not path.startswith("/monitor/") and not path.startswith("/auth/"):
                try:
                    actor = client if client else (None, "Administrator" if admin else "Anonymous")
                    store.record_request(actor, request.method, path, status, model,
                                         input_tokens, output_tokens,
                                         round((time.monotonic() - started) * 1000, 1),
                                         "client" if client else "admin" if admin else "anonymous")
                except Exception:
                    config.log.exception("Unable to persist request metrics")
