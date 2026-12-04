"""
Model registry and capability validation for the Pi169 SDK.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pi169.exceptions import UnsupportedParamsError


@dataclass(frozen=True)
class ModelSpec:
    """Specifications and capability flags for a 169Pi model."""

    model_id: str
    display_name: str
    context_window: int
    min_max_tokens: int
    max_max_tokens: int
    default_max_tokens: int
    is_pure_reasoning: bool = False
    supports_thinking_toggle: bool = False
    supports_images: bool = False
    supports_video: bool = False
    supports_tools: bool = False


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "alpie-32b": ModelSpec(
        model_id="alpie-32b",
        display_name="Alpie Core",
        context_window=65536,
        min_max_tokens=1,
        max_max_tokens=16384,
        default_max_tokens=1000,
        is_pure_reasoning=True,
        supports_thinking_toggle=False,
        supports_images=False,
        supports_video=False,
        supports_tools=False,
    ),
    "alpie_seed": ModelSpec(
        model_id="alpie_seed",
        display_name="Alpie Seed",
        context_window=262144,
        min_max_tokens=500,
        max_max_tokens=100000,
        default_max_tokens=1024,
        is_pure_reasoning=False,
        supports_thinking_toggle=True,
        supports_images=True,
        supports_video=True,
        supports_tools=True,
    ),
}


def get_model_spec(model: str) -> Optional[ModelSpec]:
    """Return the ModelSpec for a known model identifier, or None if custom/unknown."""
    return MODEL_REGISTRY.get(model)


def get_default_max_tokens(model: str) -> int:
    """Return the default max_tokens value for a model (1024 for 'alpie_seed', 1000 for 'alpie-32b' or custom models)."""
    spec = get_model_spec(model)
    if spec is not None:
        return spec.default_max_tokens
    return 1000


def _messages_have_multimodal_content(messages: List[Any]) -> bool:
    """Check whether any message contains non-text content blocks (e.g., image_url)."""
    for msg in messages:
        content = msg.content if hasattr(msg, "content") else msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") != "text":
                    return True
    return False


def validate_request_for_model(
    model: str,
    messages: List[Any],
    max_tokens: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    enable_thinking: Optional[bool] = None,
) -> None:
    """
    Validate request parameters against known model constraints before sending.

    Raises:
        UnsupportedParamsError: If parameters violate model limits or capabilities.
    """
    spec = get_model_spec(model)
    if spec is None:
        return

    if max_tokens < spec.min_max_tokens or max_tokens > spec.max_max_tokens:
        raise UnsupportedParamsError(
            f"Model '{model}' requires max_tokens between {spec.min_max_tokens} "
            f"and {spec.max_max_tokens}, got {max_tokens}."
        )

    if not spec.supports_images and _messages_have_multimodal_content(messages):
        raise UnsupportedParamsError(
            f"Model '{model}' is a text-only pure reasoning model and does not accept "
            f"image or video inputs. Use 'alpie_seed' for multimodal requests."
        )

    if not spec.supports_tools and (tools is not None or tool_choice is not None):
        raise UnsupportedParamsError(
            f"Model '{model}' is a pure reasoning model and does not support tool calling. "
            f"Use 'alpie_seed' for tool calling."
        )

    if not spec.supports_thinking_toggle and enable_thinking is not None:
        raise UnsupportedParamsError(
            f"Model '{model}' does not support toggling 'enable_thinking'. "
            f"Use 'alpie_seed' for optional thinking mode (defaults to non-thinking)."
        )