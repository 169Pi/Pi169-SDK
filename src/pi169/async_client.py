"""
Asynchronous client class for the Alpie SDK.
"""

from __future__ import annotations

import json
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional, Union
from uuid import uuid4

import httpx

from pi169.exceptions import (
    APIError,
    AuthError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    EngineOverloadedError,
    KeyNotActive,
    LimitExceededError,
    ModelNotFoundError,
    RateLimitError,
    ServerError,
    TimeoutError as Pi169TimeoutError,
    UnsupportedParamsError,
)

from pi169.alpie_types import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    StreamChunk,
)
from pi169.model_registry import (
    get_default_max_tokens,
    validate_request_for_model,
)

from pi169.memory.config import MemoryConfig
from pi169.memory.models import MemoryType, Message

if TYPE_CHECKING:
    from pi169.memory.manager import MemoryManager


def _extract_text_from_content(
    content: Optional[Union[str, List[Dict[str, Any]]]],
) -> str:
    """Extract plain text from string or multimodal content blocks for memory storage."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and part.get("text")
            and not part.get("text", "").startswith("[Video Frame at ")
        ]
        return "\n".join(text_parts)
    return str(content)


def _strip_reasoning_tokens(text: str) -> str:
    """Remove <think>...</think> reasoning blocks before storing assistant memory."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    return cleaned.strip()


class AsyncPi169Client:
    """
    Asynchronous client for interacting with the 169Pi API.

    Supports both `alpie-32b` (Alpie Core) and `alpie_seed` (Alpie Seed multimodal
    + tool calling), with automatic session-isolated local memory.

    Args:
        api_key: Your 169Pi API key.
        base_url: Base URL for the API.
        timeout: Request timeout in seconds.
        max_retries: Number of retries. Reserved for future retry logic.
        memory: Enable automatic session memory by default (True).
        session_id: Optional session identifier (auto-generated per client if omitted).
        memory_config: Optional local memory configuration.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.169pi.com/v1",
        timeout: float = 60.0,
        max_retries: int = 2,
        memory: bool = True,
        session_id: str | None = None,
        memory_config: MemoryConfig | None = None,
    ):
        if not api_key:
            raise AuthError("API key is required")

        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.memory = memory
        self.session_id = session_id or f"session-{uuid4().hex[:12]}"

        self.memory_config = memory_config or MemoryConfig()
        self._memory_manager: MemoryManager | None = None

        self._http_client = httpx.AsyncClient(
            timeout=self.timeout
        )

        self.chat = AsyncChatCompletions(self)

    # ------------------------------------------------------------------
    # HTTP Helpers
    # ------------------------------------------------------------------

    def _get_headers(self, stream: bool = False) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        if stream:
            headers["Accept"] = "text/event-stream"

        return headers

    def _handle_error_response(
        self,
        response: httpx.Response,
    ) -> None:
        """Handle error responses from the API."""
        try:
            error_data = response.json()
        except Exception:
            error_data = {
                "error": {
                    "message": response.text or "Unknown error"
                }
            }

        error_info = error_data.get("error", {})

        if isinstance(error_info, dict):
            message = (
                error_info.get("message")
                or error_data.get("detail")
                or error_data.get("error_description")
                or str(error_info)
                or response.text
                or "Unknown error"
            )
            error_type = error_info.get("type", "unknown")
        else:
            message = (
                str(error_info)
                or error_data.get("message")
                or error_data.get("detail")
                or response.text
                or "Unknown error"
            )
            error_type = "unknown"

        status_code = response.status_code

        if status_code == 401:
            if message.lower() in ["error", "unauthorized", ""]:
                message = (
                    "Invalid API key. Please check your API key "
                    "and try again."
                )
            raise AuthError(message, status_code, error_data)

        if status_code == 400:
            if error_type == "content_policy_violation":
                raise ContentPolicyViolationError(
                    message, status_code, error_data
                )
            elif error_type == "context_window_exceeded":
                raise ContextWindowExceededError(
                    message, status_code, error_data
                )
            elif error_type == "unsupported_params":
                raise UnsupportedParamsError(
                    message, status_code, error_data
                )
            else:
                raise APIError(message, status_code, error_data)

        if status_code == 402:
            if error_type == "limit_exceeded":
                raise LimitExceededError(
                    message, status_code, error_data
                )
            elif error_type == "key_not_active":
                raise KeyNotActive(
                    message, status_code, error_data
                )
            else:
                raise APIError(message, status_code, error_data)

        if status_code == 403:
            raise ContentPolicyViolationError(
                message, status_code, error_data
            )

        if status_code == 404:
            raise ModelNotFoundError(
                message, status_code, error_data
            )

        if status_code == 429:
            raise RateLimitError(
                message, status_code, error_data
            )

        if status_code == 503:
            raise EngineOverloadedError(
                message, status_code, error_data
            )

        if status_code == 504:
            raise Pi169TimeoutError(
                message, status_code, error_data
            )

        if 500 <= status_code <= 599:
            raise ServerError(
                f"Server error {status_code}: {message}",
                status_code,
                error_data,
            )

        raise APIError(
            f"API error {status_code}: {message}",
            status_code,
            error_data,
        )

    # ------------------------------------------------------------------
    # Memory Subsystem
    # ------------------------------------------------------------------

    def _get_memory_manager(self) -> MemoryManager:
        """
        Lazily initialize the local memory subsystem.
        """
        if self._memory_manager is not None:
            return self._memory_manager

        # Imported lazily: these need the optional "memory" extra
        try:
            from pi169.memory.backends.sqlite import SQLiteStorage
            from pi169.memory.embeddings import SentenceTransformerEmbeddingProvider
            from pi169.memory.manager import MemoryManager
            from pi169.memory.vector_store import FAISSVectorStore
        except ImportError:
            warnings.warn(
                'Session memory is unavailable. Install it with: pip install "pi169[memory]"',
                stacklevel=2,
            )
            raise

        config = self.memory_config
        memory_path = Path(config.storage_path)

        storage = SQLiteStorage(
            memory_path / "memory.db"
        )

        embedding_provider = (
            SentenceTransformerEmbeddingProvider()
        )

        vector_store = FAISSVectorStore(
            dimension=embedding_provider.dimension,
            storage_path=memory_path,
        )

        manager = MemoryManager(
            storage=storage,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            top_k=config.top_k,
            similarity_threshold=config.similarity_threshold,
            recent_messages=config.recent_messages,
        )

        try:
            manager.initialize()
        except Exception:
            try:
                manager.close()
            except Exception:
                pass
            raise

        self._memory_manager = manager

        return manager

    # ------------------------------------------------------------------
    # Client Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """
        Close the async HTTP client and local memory subsystem.
        """
        if self._memory_manager is not None:
            try:
                self._memory_manager.close()
            finally:
                self._memory_manager = None

        if not self._http_client.is_closed:
            await self._http_client.aclose()

    async def __aenter__(self) -> "AsyncPi169Client":
        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        await self.close()


class AsyncChatCompletions:
    """
    Async handler for chat completion endpoints.

    Supports standard and streaming responses with automatic session memory,
    multimodal inputs (`alpie_seed`), tool calling (`alpie_seed`), and optional
    thinking toggle (`alpie_seed`).
    """

    def __init__(self, client: AsyncPi169Client):
        self.client = client
        self.completions = self

    # ------------------------------------------------------------------
    # Public Create
    # ------------------------------------------------------------------

    async def create(
        self,
        model: str,
        messages: List[Union[ChatMessage, dict]],
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        stream: bool = False,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        parallel_tool_calls: Optional[bool] = None,
        enable_thinking: Optional[bool] = None,
        memory: bool | None = None,
        session_id: str | None = None,
    ) -> Union[
        ChatCompletionResponse,
        AsyncIterator[StreamChunk],
    ]:
        """
        Create an asynchronous model response.

        Memory is enabled automatically per client session. Pass `memory=False`
        for stateless requests or `session_id="..."` to target a named session.
        For `alpie_seed`, thinking is disabled by default; pass `enable_thinking=True`
        to enable step-by-step `<think>` reasoning traces.
        """
        resolved_max_tokens = (
            max_tokens if max_tokens is not None else get_default_max_tokens(model)
        )

        chat_messages: list[ChatMessage] = []

        for msg in messages:
            if isinstance(msg, ChatMessage):
                chat_messages.append(msg)
            elif isinstance(msg, dict):
                if "role" not in msg:
                    raise APIError(
                        "Message is missing required field: 'role'"
                    )
                if "content" not in msg and "tool_calls" not in msg:
                    raise APIError(
                        "Message is missing required field: 'content'"
                    )
                chat_messages.append(
                    ChatMessage.from_dict(msg)
                )
            else:
                raise APIError(
                    f"Invalid message type: {type(msg)}"
                )

        # alpie_seed is non-thinking unless explicitly enabled
        if model == "alpie_seed" and enable_thinking is None:
            enable_thinking = False

        # Validate model constraints (max_tokens bounds, multimodal, tools, thinking toggle)
        validate_request_for_model(
            model=model,
            messages=chat_messages,
            max_tokens=resolved_max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            enable_thinking=enable_thinking,
        )

        original_chat_messages = list(chat_messages)

        memory_manager: MemoryManager | None = None
        memory_session_id: str | None = None
        current_memory_message: Message | None = None

        use_memory = (
            memory
            if memory is not None
            else (True if session_id is not None else self.client.memory)
        )
        active_session_id = session_id or self.client.session_id

        if use_memory:
            try:
                memory_manager = (
                    self.client._get_memory_manager()
                )

                memory_manager.get_or_create_session(
                    active_session_id
                )

                current_memory_message = (
                    self._prepare_current_user_message(
                        manager=memory_manager,
                        session_id=active_session_id,
                        messages=chat_messages,
                    )
                )

                system_messages = [
                    msg
                    for msg in chat_messages
                    if msg.role == "system"
                ]

                context = memory_manager.build_context(
                    session_id=active_session_id,
                    current_message=current_memory_message,
                )

                context_messages = [
                    ChatMessage(
                        role=msg["role"],
                        content=msg["content"],
                    )
                    for msg in context
                ]

                latest_user = next(
                    (m for m in reversed(original_chat_messages) if m.role == "user"),
                    None,
                )
                if (
                    latest_user is not None
                    and isinstance(latest_user.content, list)
                    and context_messages
                    and context_messages[-1].role == "user"
                ):
                    context_messages[-1].content = latest_user.content

                chat_messages = (
                    system_messages
                    + context_messages
                )

                memory_session_id = active_session_id

            except Exception:
                if (
                    self.client.memory_config.fail_mode
                    == "strict"
                ):
                    raise

                memory_manager = None
                memory_session_id = None
                current_memory_message = None
                chat_messages = original_chat_messages

        request = ChatCompletionRequest(
            model=model,
            messages=chat_messages,
            max_tokens=resolved_max_tokens,
            temperature=temperature,
            stream=stream,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            enable_thinking=enable_thinking,
        )

        if stream:
            return self._create_streaming(
                request,
                memory_manager=memory_manager,
                session_id=memory_session_id,
                current_message=current_memory_message,
            )

        return await self._create_non_streaming(
            request,
            memory_manager=memory_manager,
            session_id=memory_session_id,
            current_message=current_memory_message,
        )

    # ------------------------------------------------------------------
    # Memory Message Helpers
    # ------------------------------------------------------------------

    def _prepare_current_user_message(
        self,
        *,
        manager: MemoryManager,
        session_id: str,
        messages: list[ChatMessage],
    ) -> Message | None:
        current_user: ChatMessage | None = None

        for msg in reversed(messages):
            if msg.role == "user":
                current_user = msg
                break

        if current_user is None:
            return None

        text_content = _extract_text_from_content(current_user.content)
        if not text_content.strip():
            return None

        session = manager.get_or_create_session(
            session_id
        )

        now = datetime.now(timezone.utc)

        return Message(
            id=str(uuid4()),
            session_id=session_id,
            turn_id=str(uuid4()),
            role="user",
            content=text_content,
            sequence=session.message_count + 1,
            created_at=now,
            token_count=None,
            metadata={},
        )

    def _persist_turn(
        self,
        *,
        manager: MemoryManager,
        session_id: str,
        user_message: Message | None,
        assistant_content: Optional[str],
    ) -> None:
        if not assistant_content:
            return

        assistant_content = _strip_reasoning_tokens(assistant_content)
        if not assistant_content:
            return

        session = manager.get_or_create_session(
            session_id
        )

        now = datetime.now(timezone.utc)

        if user_message is not None:
            manager.save_message(user_message)
            session = manager.get_or_create_session(
                session_id
            )

        turn_id = (
            user_message.turn_id
            if user_message is not None
            else str(uuid4())
        )

        assistant_message = Message(
            id=str(uuid4()),
            session_id=session_id,
            turn_id=turn_id,
            role="assistant",
            content=assistant_content,
            sequence=session.message_count + 1,
            created_at=now,
            token_count=None,
            metadata={},
        )

        manager.save_message(
            assistant_message
        )

        if user_message is not None:
            memory_content = (
                f"User: {user_message.content}\n"
                f"Assistant: {assistant_content}"
            )
        else:
            memory_content = (
                f"Assistant: {assistant_content}"
            )

        manager.save_memory(
            session_id=session_id,
            content=memory_content,
            memory_type=MemoryType.CONVERSATION,
            source_message_id=assistant_message.id,
        )

    # ------------------------------------------------------------------
    # Non-Streaming Execution
    # ------------------------------------------------------------------

    async def _create_non_streaming(
        self,
        request: ChatCompletionRequest,
        *,
        memory_manager: MemoryManager | None = None,
        session_id: str | None = None,
        current_message: Message | None = None,
    ) -> ChatCompletionResponse:
        url = (
            f"{self.client.base_url}"
            "/chat/completions"
        )

        headers = self.client._get_headers(
            stream=False
        )

        payload = request.to_dict()

        try:
            response = await self.client._http_client.post(
                url,
                headers=headers,
                json=payload,
            )

            if response.status_code != 200:
                self.client._handle_error_response(
                    response
                )

            data = response.json()

            result = ChatCompletionResponse.from_dict(
                data
            )

            if (
                memory_manager is not None
                and session_id is not None
                and result.choices
            ):
                assistant_content = _extract_text_from_content(
                    result.choices[0].message.content
                )

                try:
                    self._persist_turn(
                        manager=memory_manager,
                        session_id=session_id,
                        user_message=current_message,
                        assistant_content=assistant_content,
                    )
                except Exception:
                    if (
                        self.client.memory_config.fail_mode
                        == "strict"
                    ):
                        raise

            return result

        except httpx.TimeoutException as exc:
            raise Pi169TimeoutError(
                str(exc)
            )

        except httpx.HTTPError as exc:
            raise APIError(
                f"Network error: {str(exc)}"
            )

        except (
            AuthError,
            RateLimitError,
            APIError,
            ContentPolicyViolationError,
            ContextWindowExceededError,
            UnsupportedParamsError,
            ModelNotFoundError,
            ServerError,
            LimitExceededError,
            EngineOverloadedError,
            KeyNotActive,
        ):
            raise

        except Exception as exc:
            raise APIError(
                f"Unexpected error: {str(exc)}"
            )

    # ------------------------------------------------------------------
    # Streaming Execution
    # ------------------------------------------------------------------

    def _create_streaming(
        self,
        request: ChatCompletionRequest,
        *,
        memory_manager: MemoryManager | None = None,
        session_id: str | None = None,
        current_message: Message | None = None,
    ) -> AsyncIterator[StreamChunk]:
        return self._stream_generator(
            request,
            memory_manager=memory_manager,
            session_id=session_id,
            current_message=current_message,
        )

    async def _stream_generator(
        self,
        request: ChatCompletionRequest,
        *,
        memory_manager: MemoryManager | None = None,
        session_id: str | None = None,
        current_message: Message | None = None,
    ) -> AsyncIterator[StreamChunk]:
        url = (
            f"{self.client.base_url}"
            "/chat/completions"
        )

        headers = self.client._get_headers(
            stream=True
        )

        payload = request.to_dict()

        assistant_parts: list[str] = []

        try:
            async with self.client._http_client.stream(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=None,
            ) as response:

                if response.status_code != 200:
                    await response.aread()

                    self.client._handle_error_response(
                        response
                    )

                async for chunk in response.aiter_text():

                    if "data: " not in chunk:
                        continue

                    for part in chunk.strip().split(
                        "\n\n"
                    ):
                        part = part.strip()

                        if part == "data: [DONE]":

                            if (
                                memory_manager is not None
                                and session_id is not None
                            ):
                                assistant_content = (
                                    "".join(
                                        assistant_parts
                                    )
                                )

                                try:
                                    self._persist_turn(
                                        manager=memory_manager,
                                        session_id=session_id,
                                        user_message=current_message,
                                        assistant_content=assistant_content,
                                    )

                                except Exception:
                                    if (
                                        self.client.memory_config.fail_mode
                                        == "strict"
                                    ):
                                        raise

                            return

                        if not part.startswith(
                            "data: "
                        ):
                            continue

                        try:
                            data_json = json.loads(
                                part[6:]
                            )

                            if "error" in data_json:
                                message = (
                                    data_json["error"].get(
                                        "message",
                                        "Unknown error",
                                    )
                                )

                                raise APIError(
                                    f"Streaming error: {message}",
                                    response_data=data_json,
                                )

                            stream_chunk = (
                                StreamChunk.from_dict(
                                    data_json
                                )
                            )

                            if (
                                stream_chunk.delta_content
                            ):
                                assistant_parts.append(
                                    stream_chunk.delta_content
                                )

                            yield stream_chunk

                        except json.JSONDecodeError:
                            continue

        except httpx.TimeoutException as exc:
            raise Pi169TimeoutError(
                str(exc)
            )

        except httpx.HTTPError as exc:
            raise APIError(
                f"Network error: {str(exc)}"
            )

        except (
            AuthError,
            RateLimitError,
            APIError,
            ContentPolicyViolationError,
            ContextWindowExceededError,
            UnsupportedParamsError,
            ModelNotFoundError,
            ServerError,
            EngineOverloadedError,
            LimitExceededError,
            KeyNotActive,
        ):
            raise

        except Exception as exc:
            raise APIError(
                f"Unexpected streaming error: {str(exc)}"
            )


__all__ = [
    "AsyncPi169Client",
    "AsyncChatCompletions",
]