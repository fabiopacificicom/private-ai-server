"""Administrator session and client-key management routes."""

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from auth import get_auth_store

router = APIRouter(prefix="/auth", tags=["system"])


class LoginRequest(BaseModel):
    password: str = Field(max_length=1024)


class KeyRequest(BaseModel):
    name: str


class EnforcementRequest(BaseModel):
    enabled: bool


@router.get("/session")
async def session(request: Request):
    """Report administrator setup and current session status."""
    store = get_auth_store()
    token = request.cookies.get("pai_session", "")
    return {"configured": store.configured(), "authenticated": bool(token and store.valid_session(token))}


@router.post("/login")
async def login(payload: LoginRequest, request: Request, response: Response):
    """Authenticate an administrator and issue an HttpOnly session."""
    store = get_auth_store()
    if not store.configured():
        raise HTTPException(status_code=503, detail="Run python src/auth.py locally to configure an administrator")
    token = store.login(payload.password)
    if not token:
        raise HTTPException(status_code=401, detail="Invalid credentials or login temporarily locked")
    response.set_cookie("pai_session", token, httponly=True, secure=request.url.scheme == "https",
                        samesite="strict", max_age=43200, path="/")
    return {"authenticated": True}


@router.post("/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get("pai_session", "")
    if token:
        get_auth_store().logout(token)
    response.delete_cookie("pai_session", path="/")
    return {"authenticated": False}


@router.get("/keys")
async def keys():
    return {"keys": get_auth_store().list_keys()}


@router.get("/requests")
async def requests():
    return {"requests": get_auth_store().recent_requests()}


@router.post("/keys")
async def create_key(payload: KeyRequest):
    try:
        key_id, token = get_auth_store().create_key(payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": key_id, "key": token}


@router.delete("/keys/{key_id}")
async def revoke_key(key_id: str):
    if not get_auth_store().revoke_key(key_id):
        raise HTTPException(status_code=404, detail="Active key not found")
    return {"revoked": True}


@router.get("/enforcement")
async def enforcement():
    return {"enabled": get_auth_store().enforcement()}


@router.put("/enforcement")
async def update_enforcement(payload: EnforcementRequest):
    try:
        get_auth_store().set_enforcement(payload.enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"enabled": payload.enabled}
