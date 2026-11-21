from typing import Optional, List, Dict, Any, Union, Literal
from pydantic import BaseModel, Field


class GlbAsset(BaseModel):
    """A persisted self-contained GLB returned as base64."""

    type: Literal["model"]
    format: Literal["glb"]
    mime_type: Literal["model/gltf-binary"]
    encoding: Literal["base64"]
    id: str = Field(description="Opaque filename of the asset in the server user's 3D directory.")
    data: str = Field(description="Base64-encoded self-contained GLB 2.0 bytes.", json_schema_extra={"format": "byte"})


class GeneratedImage(BaseModel):
    """The intermediate image returned by the text-to-3D pipeline."""

    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    encoding: Literal["base64"]
    data: str = Field(description="Base64-encoded image bytes.", json_schema_extra={"format": "byte"})


class ImageTo3DResponse(BaseModel):
    """Image-to-3D result containing one persisted model asset."""

    model: str
    assets: List[GlbAsset]


class TextTo3DResponse(ImageTo3DResponse):
    """Image-to-3D result with the intermediate image."""

    image: GeneratedImage


class ChatResponseMessage(BaseModel):
    role: str
    content: str


class ChatResponse(BaseModel):
    """Non-streaming chat response; assets are present only for 3D scenes."""

    model: str
    created_at: str
    message: ChatResponseMessage
    done: bool
    done_reason: str
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None
    assets: Optional[List[GlbAsset]] = Field(default=None, description="Present when scene_3d is enabled.")


class ChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, str]]
    max_tokens: int = Field(default=512, description="Explicit output limit. If omitted for scene_3d, the remaining model context is used.")
    temperature: float = 0.7
    stream: bool = False
    timeout: Optional[int] = 600
    scene_3d: bool = Field(default=False, description="Generate a primitive GLB scene; requires stream=false.")


class RoutingRequest(BaseModel):
    """Request a local text-model classification without executing a pipeline."""

    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=20000)
    has_image: bool = False
    clarification: str = Field(default="", max_length=2000)


class MultimodalMessage(BaseModel):
    role: str
    # Accepts plain text or HF-style content blocks: [{"type":"image","url":"..."}, ...]
    content: Union[str, List[Dict[str, Any]]]
    images: Optional[List[str]] = None  # base64 or https:// URLs
    audio: Optional[str] = None         # base64 WAV/MP3/FLAC
    video: Optional[str] = None         # base64 MP4 or https:// URL


class MultimodalChatRequest(BaseModel):
    model: str
    messages: List[MultimodalMessage]
    max_tokens: int = 512
    temperature: float = 0.7
    stream: bool = False
    timeout: Optional[int] = 600


# ── OpenAI-compatible chat completions (tools) ────────────────────────────────


class OpenAIFunction(BaseModel):
    name: str
    description: Optional[str] = ""
    parameters: Optional[Dict[str, Any]] = None


class OpenAIToolFunction(BaseModel):
    type: str = "function"
    function: OpenAIFunction


class OpenAIToolCall(BaseModel):
    id: Optional[str] = None
    type: str = "function"
    function: Dict[str, Any] = {}


class OpenAIMessage(BaseModel):
    role: str
    content: Optional[Union[str, None]] = None
    tool_calls: Optional[List[OpenAIToolCall]] = None
    tool_call_id: Optional[str] = None


class OpenAIChatRequest(BaseModel):
    model: str
    messages: List[OpenAIMessage]
    tools: Optional[List[OpenAIToolFunction]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: float = 0.7
    stream: bool = False
