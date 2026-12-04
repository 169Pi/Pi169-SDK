"""
Data structures and type definitions for the Pi169 SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class FunctionCall:
    """Represents the function name and JSON-encoded arguments invoked by a model."""

    name: str
    arguments: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "arguments": self.arguments,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FunctionCall":
        return cls(
            name=data.get("name", ""),
            arguments=data.get("arguments", "{}"),
        )


@dataclass
class ToolCall:
    """Represents a tool call returned by a tool-capable model (e.g., alpie_seed)."""

    id: str
    function: FunctionCall
    type: str = "function"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCall":
        return cls(
            id=data.get("id", ""),
            type=data.get("type", "function"),
            function=FunctionCall.from_dict(data.get("function", {})),
        )


@dataclass
class ChatMessage:
    """
    Represents a single message in a chat conversation.

    Supports plain text strings, multimodal content block lists (text + image_url),
    reasoning traces (`reasoning`), assistant tool_calls, and tool response messages.
    """

    role: str
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    reasoning: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"role": self.role}
        if self.content is not None:
            payload["content"] = self.content
        if self.tool_calls is not None:
            payload["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        raw_tool_calls = data.get("tool_calls")
        parsed_tool_calls = (
            [ToolCall.from_dict(tc) for tc in raw_tool_calls]
            if raw_tool_calls
            else None
        )
        return cls(
            role=data["role"],
            content=data.get("content"),
            reasoning=data.get("reasoning") or data.get("reasoning_content"),
            tool_calls=parsed_tool_calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class ChatCompletionRequest:
    """Request payload for /chat/completions."""

    model: str
    messages: List[ChatMessage]
    max_tokens: int = 1000
    temperature: float = 1.0
    stream: bool = False
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    enable_thinking: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in self.messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": self.stream,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }
        if self.tools is not None:
            payload["tools"] = self.tools
        if self.tool_choice is not None:
            payload["tool_choice"] = self.tool_choice
        if self.parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = self.parallel_tool_calls
        if self.enable_thinking is not None:
            payload["enable_thinking"] = self.enable_thinking
            payload["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking
            }
        return payload


@dataclass
class UsageStats:
    """Token usage statistics returned by the API."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "UsageStats":
        if not data:
            return cls()
        return cls(
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
        )


Usage = UsageStats


@dataclass
class ChatCompletionChoice:
    """Single completion choice in a non-streaming response."""

    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatCompletionChoice":
        return cls(
            index=data.get("index", 0),
            message=ChatMessage.from_dict(data.get("message", {"role": "assistant"})),
            finish_reason=data.get("finish_reason"),
        )


@dataclass
class ChatCompletionResponse:
    """Standard non-streaming response from /chat/completions."""

    id: str
    model: str
    created: int
    choices: List[ChatCompletionChoice]
    object: str = "chat.completion"
    usage: UsageStats = field(default_factory=UsageStats)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatCompletionResponse":
        return cls(
            id=data.get("id", ""),
            object=data.get("object", "chat.completion"),
            created=data.get("created", 0),
            model=data.get("model", ""),
            choices=[
                ChatCompletionChoice.from_dict(c) for c in data.get("choices", [])
            ],
            usage=UsageStats.from_dict(data.get("usage")),
        )


@dataclass
class StreamChunk:
    """Parsed Server-Sent Event (SSE) chunk for streaming chat completions."""

    id: str
    model: str
    created: int
    choices: List[Dict[str, Any]]
    delta_content: str = ""
    delta_reasoning: str = ""
    delta_tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamChunk":
        choices = data.get("choices", [])
        delta_content = ""
        delta_reasoning = ""
        delta_tool_calls: List[Dict[str, Any]] = []
        finish_reason = None

        if choices:
            first = choices[0]
            delta = first.get("delta") or {}
            delta_content = delta.get("content") or ""
            delta_reasoning = (
                delta.get("reasoning") or delta.get("reasoning_content") or ""
            )
            delta_tool_calls = delta.get("tool_calls") or []
            finish_reason = first.get("finish_reason")

        return cls(
            id=data.get("id", ""),
            model=data.get("model", ""),
            created=data.get("created", 0),
            choices=choices,
            delta_content=delta_content,
            delta_reasoning=delta_reasoning,
            delta_tool_calls=delta_tool_calls,
            finish_reason=finish_reason,
        )


__all__ = [
    "FunctionCall",
    "ToolCall",
    "ChatMessage",
    "ChatCompletionRequest",
    "UsageStats",
    "Usage",
    "ChatCompletionChoice",
    "ChatCompletionResponse",
    "StreamChunk",
]