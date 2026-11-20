from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel


class ChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, str]]
    max_tokens: int = 512
    temperature: float = 0.7
    stream: bool = False
    timeout: Optional[int] = 600
    scene_3d: bool = False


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
