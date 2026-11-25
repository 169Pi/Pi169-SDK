"""
Type definitions for the pi169 SDK.
"""

from typing import List, Optional, Dict, Any, Literal, Union
from dataclasses import dataclass, field


@dataclass
class FunctionCall:
    """Represents a function invocation requested by the model."""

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
    """Represents a tool call returned by an assistant message."""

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
    """Represents a chat message (text, multimodal, assistant tool call, or tool result)."""

    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API requests."""
        payload: Dict[str, Any] = {"role": self.role}
        if self.content is not None:
            payload["content"] = self.content
        if self.tool_calls:
            payload["tool_calls"] = [
                tc.to_dict() if isinstance(tc, ToolCall) else tc
                for tc in self.tool_calls
            ]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        """Create a ChatMessage from a dictionary."""
        raw_tool_calls = data.get("tool_calls")
        tool_calls = None
        if raw_tool_calls:
            tool_calls = [
                tc if isinstance(tc, ToolCall) else ToolCall.from_dict(tc)
                for tc in raw_tool_calls
            ]

        return cls(
            role=data.get("role", "user"),
            content=data.get("content"),
            tool_calls=tool_calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class Usage:
    """Token usage information."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ChatCompletionChoice:
    """Represents a single completion choice."""

    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


@dataclass
class ChatCompletionResponse:
    """Response from the chat completion API."""

    id: str
    model: str
    choices: List[ChatCompletionChoice]
    created: int
    usage: Optional[Usage] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatCompletionResponse":
        """Create a ChatCompletionResponse from API response data."""
        choices = []
        for choice_data in data.get("choices", []):
            message_data = choice_data.get("message", {})
            raw_tool_calls = message_data.get("tool_calls")
            tool_calls = (
                [ToolCall.from_dict(tc) for tc in raw_tool_calls]
                if raw_tool_calls
                else None
            )
            message = ChatMessage(
                role=message_data.get("role", "assistant"),
                content=message_data.get("content"),
                tool_calls=tool_calls,
                tool_call_id=message_data.get("tool_call_id"),
                name=message_data.get("name"),
            )
            choice = ChatCompletionChoice(
                index=choice_data.get("index", 0),
                message=message,
                finish_reason=choice_data.get("finish_reason"),
            )
            choices.append(choice)

        usage_data = data.get("usage", {})
        usage = (
            Usage(
                prompt_tokens=usage_data.get("prompt_tokens", 0),
                completion_tokens=usage_data.get("completion_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0),
            )
            if usage_data
            else None
        )

        return cls(
            id=data.get("id", ""),
            model=data.get("model", ""),
            choices=choices,
            created=data.get("created", 0),
            usage=usage,
        )


@dataclass
class StreamChunk:
    """Represents a chunk from a streaming response."""

    id: str
    model: str
    choices: List[Dict[str, Any]]
    created: int
    delta_content: str = ""
    delta_tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamChunk":
        """Create a StreamChunk from streaming API data."""
        choices = data.get("choices", [])
        delta_content = ""
        delta_tool_calls: List[Dict[str, Any]] = []
        finish_reason = None

        if choices:
            delta = choices[0].get("delta", {})
            delta_content = delta.get("content") or ""
            delta_tool_calls = delta.get("tool_calls") or []
            finish_reason = choices[0].get("finish_reason")

        return cls(
            id=data.get("id", ""),
            model=data.get("model", ""),
            choices=choices,
            created=data.get("created", 0),
            delta_content=delta_content,
            delta_tool_calls=delta_tool_calls,
            finish_reason=finish_reason,
        )


@dataclass
class ChatCompletionRequest:
    """Request parameters for chat completion."""

    model: str
    messages: List[ChatMessage]
    max_tokens: int = 16384
    temperature: float = 1.0
    stream: bool = False
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API requests."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [msg.to_dict() for msg in self.messages],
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
        return payload