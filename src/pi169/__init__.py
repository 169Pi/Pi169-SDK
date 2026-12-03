"""
Pi169 SDK
"""

from .client import Pi169Client
from .async_client import AsyncPi169Client
from .exceptions import (
    Pi169Error,
    AlpieError,
    APIError,
    AuthError,
    RateLimitError,
    TimeoutError,
    ServerError,
    EngineOverloadedError,
    ModelNotFoundError,
    LimitExceededError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    UnsupportedParamsError,
    KeyNotActive,
)

from .alpie_types import (
    FunctionCall,
    ToolCall,
    ChatMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChoice,
    StreamChunk,
    Usage,
)

from .model_registry import (
    ModelSpec,
    MODEL_REGISTRY,
    get_model_spec,
)

from .multimodal import (
    encode_image,
    extract_video_frames,
    build_multimodal_content,
)

__version__ = "0.20.3"

# Backward compatibility
Alpie = Pi169Client

__all__ = [
    # clients
    "Pi169Client",
    "AsyncPi169Client",
    "Alpie",

    # errors
    "Pi169Error",
    "AlpieError",
    "APIError",
    "AuthError",
    "RateLimitError",
    "TimeoutError",
    "ServerError",
    "EngineOverloadedError",
    "ModelNotFoundError",
    "LimitExceededError",
    "ContentPolicyViolationError",
    "ContextWindowExceededError",
    "UnsupportedParamsError",
    "KeyNotActive",

    # types
    "FunctionCall",
    "ToolCall",
    "ChatMessage",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatCompletionChoice",
    "StreamChunk",
    "Usage",

    # models & multimodal helpers
    "ModelSpec",
    "MODEL_REGISTRY",
    "get_model_spec",
    "encode_image",
    "extract_video_frames",
    "build_multimodal_content",
]
