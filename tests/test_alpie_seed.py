import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from pi169 import (
    AsyncPi169Client,
    ChatCompletionResponse,
    ChatMessage,
    Pi169Client,
    StreamChunk,
    UnsupportedParamsError,
    get_model_spec,
)
from pi169.client import _extract_text_from_content, _strip_reasoning_tokens
from pi169.model_registry import get_default_max_tokens


def test_model_registry_specs():
    seed = get_model_spec("alpie_seed")
    assert seed is not None
    assert seed.is_pure_reasoning is False
    assert seed.supports_images is True
    assert seed.supports_video is True
    assert seed.supports_tools is True
    assert seed.min_max_tokens == 500
    assert seed.max_max_tokens == 100000
    assert get_model_spec("unknown-custom-model") is None


def test_default_max_tokens():
    assert get_default_max_tokens("alpie-32b") == 1000
    assert get_default_max_tokens("alpie_seed") == 1024
    assert get_default_max_tokens("custom-model") == 1000


def test_alpie_seed_rejects_max_tokens_below_500():
    client = Pi169Client(api_key="test-key")
    with pytest.raises(UnsupportedParamsError, match="between 500 and 100000"):
        client.chat.completions.create(
            model="alpie_seed",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=200,
        )


def test_alpie_seed_rejects_max_tokens_above_100000():
    client = Pi169Client(api_key="test-key")
    with pytest.raises(UnsupportedParamsError, match="between 500 and 100000"):
        client.chat.completions.create(
            model="alpie_seed",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=150000,
        )


def test_alpie_core_rejects_multimodal_images():
    client = Pi169Client(api_key="test-key")
    multimodal_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        }
    ]
    with pytest.raises(UnsupportedParamsError, match="does not accept image or video"):
        client.chat.completions.create(
            model="alpie-32b",
            messages=multimodal_messages,
        )


def test_alpie_core_rejects_tools():
    client = Pi169Client(api_key="test-key")
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
    with pytest.raises(UnsupportedParamsError, match="does not support tool calling"):
        client.chat.completions.create(
            model="alpie-32b",
            messages=[{"role": "user", "content": "Run ping"}],
            tools=tools,
        )


def test_tool_call_response_parsing_and_roundtrip():
    raw_api_response = {
        "id": "chatcmpl-seed-123",
        "model": "alpie_seed",
        "created": 1730000000,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Patna"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60},
    }

    parsed = ChatCompletionResponse.from_dict(raw_api_response)
    msg = parsed.choices[0].message

    assert parsed.choices[0].finish_reason == "tool_calls"
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_abc123"
    assert msg.tool_calls[0].function.name == "get_weather"
    assert json.loads(msg.tool_calls[0].function.arguments) == {"city": "Patna"}

    serialized = msg.to_dict()
    assert serialized["role"] == "assistant"
    assert serialized["tool_calls"][0]["function"]["name"] == "get_weather"

    tool_result_msg = ChatMessage.from_dict(
        {
            "role": "tool",
            "tool_call_id": "call_abc123",
            "name": "get_weather",
            "content": '{"temp_c": 26}',
        }
    )
    assert tool_result_msg.to_dict() == {
        "role": "tool",
        "tool_call_id": "call_abc123",
        "name": "get_weather",
        "content": '{"temp_c": 26}',
    }


def test_stream_chunk_parses_delta_tool_calls():
    chunk_data = {
        "id": "chatcmpl-stream-1",
        "model": "alpie_seed",
        "created": 1730000001,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_xyz",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":'},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ],
    }

    chunk = StreamChunk.from_dict(chunk_data)
    assert chunk.delta_content == ""
    assert len(chunk.delta_tool_calls) == 1
    assert chunk.delta_tool_calls[0]["id"] == "call_xyz"


def test_sync_client_sends_tools_and_default_max_tokens():
    client = Pi169Client(api_key="test-key")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-1",
        "model": "alpie_seed",
        "created": 1730000000,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Patna"}'},
                        }
                    ],
                },
            }
        ],
    }

    with patch("httpx.Client.post", return_value=mock_response) as mock_post:
        res = client.chat.completions.create(
            model="alpie_seed",
            messages=[{"role": "user", "content": "Weather in Patna?"}],
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,
        )

        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload["model"] == "alpie_seed"
        assert sent_payload["max_tokens"] == 1024
        assert sent_payload["tools"] == tools
        assert sent_payload["tool_choice"] == "auto"
        assert sent_payload["parallel_tool_calls"] is False
        assert res.choices[0].message.tool_calls[0].function.name == "get_weather"


def test_async_client_tool_calling():
    async def _run():
        async with AsyncPi169Client(api_key="test-key") as client:
            tools = [{"type": "function", "function": {"name": "ping", "parameters": {}}}]

            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "id": "cmpl-async-1",
                "model": "alpie_seed",
                "created": 1730000000,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_async_1",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            }

            with patch.object(client._http_client, "post", return_value=mock_response) as mock_post:
                res = await client.chat.completions.create(
                    model="alpie_seed",
                    messages=[{"role": "user", "content": "Ping"}],
                    tools=tools,
                )
                assert mock_post.call_args.kwargs["json"]["max_tokens"] == 1024
                assert res.choices[0].message.tool_calls[0].id == "call_async_1"

    asyncio.run(_run())


def test_extract_text_filters_video_frame_tags():
    content = [
        {"type": "text", "text": "Describe this demo"},
        {"type": "text", "text": "[Video Frame at 00:00.00]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}},
        {"type": "text", "text": "[Video Frame at 00:05.00]"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,def"}},
    ]
    assert _extract_text_from_content(content) == "Describe this demo"


def test_strip_reasoning_tokens():
    with_tags = "<think>Internal step-by-step reasoning here.</think>\n\nFinal clean answer."
    assert _strip_reasoning_tokens(with_tags) == "Final clean answer."

    closing_only = "Unclosed reasoning preamble.\n</think>\nClean answer only."
    assert _strip_reasoning_tokens(closing_only) == "Clean answer only."

    plain = "Direct answer without reasoning tags."
    assert _strip_reasoning_tokens(plain) == "Direct answer without reasoning tags."

