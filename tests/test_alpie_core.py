import asyncio
import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from pi169 import (
    Alpie,
    AsyncPi169Client,
    AuthError,
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatMessage,
    ContextWindowExceededError,
    EngineOverloadedError,
    KeyNotActive,
    LimitExceededError,
    ModelNotFoundError,
    Pi169Client,
    RateLimitError,
    ServerError,
    UnsupportedParamsError,
    get_model_spec,
)
from pi169.cli import main


def test_alpie_alias_points_to_pi169_client():
    assert Alpie is Pi169Client
    client = Alpie(api_key="test-key", memory=False)
    assert client.base_url == "https://api.169pi.com/v1"


def test_client_defaults_to_automatic_session_memory():
    client = Pi169Client(api_key="test-key")
    assert client.memory is True
    assert client.session_id.startswith("session-")
    assert len(client.session_id) == len("session-") + 12

    custom_client = Pi169Client(api_key="test-key", memory=False, session_id="custom-1")
    assert custom_client.memory is False
    assert custom_client.session_id == "custom-1"


def test_missing_api_key_raises_auth_error():
    with pytest.raises(AuthError):
        Pi169Client(api_key="")

    with pytest.raises(AuthError):
        AsyncPi169Client(api_key="")


def test_alpie_core_pure_reasoning_spec_and_tool_choice_rejection():
    spec = get_model_spec("alpie-32b")
    assert spec is not None
    assert spec.is_pure_reasoning is True
    assert spec.supports_images is False
    assert spec.supports_video is False
    assert spec.supports_tools is False

    client = Pi169Client(api_key="test-key", memory=False)
    with pytest.raises(UnsupportedParamsError, match="does not support tool calling"):
        client.chat.completions.create(
            model="alpie-32b",
            messages=[{"role": "user", "content": "Hello"}],
            tool_choice="auto",
        )


def test_alpie_core_allows_small_max_tokens_down_to_1():
    client = Pi169Client(api_key="test-key", memory=False)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-core-min",
        "model": "alpie-32b",
        "created": 1730000000,
        "choices": [
            {
                "index": 0,
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "4"},
            }
        ],
    }

    with patch("httpx.Client.post", return_value=mock_response) as mock_post:
        res = client.chat.completions.create(
            model="alpie-32b",
            messages=[{"role": "user", "content": "2 + 2?"}],
            max_tokens=1,
        )
        assert mock_post.call_args.kwargs["json"]["max_tokens"] == 1
        assert res.choices[0].message.content == "4"


def test_alpie_core_rejects_max_tokens_above_16384():
    client = Pi169Client(api_key="test-key", memory=False)
    with pytest.raises(UnsupportedParamsError, match="between 1 and 16384"):
        client.chat.completions.create(
            model="alpie-32b",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=20000,
        )


def test_alpie_core_rejects_zero_or_negative_max_tokens():
    client = Pi169Client(api_key="test-key", memory=False)
    with pytest.raises(UnsupportedParamsError, match="between 1 and 16384"):
        client.chat.completions.create(
            model="alpie-32b",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=0,
        )


def test_alpie_core_rejects_video_frames():
    client = Pi169Client(api_key="test-key", memory=False)
    video_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze this video"},
                {"type": "text", "text": "[Video Frame at 00:00.00]"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}},
            ],
        }
    ]
    with pytest.raises(UnsupportedParamsError, match="does not accept image or video"):
        client.chat.completions.create(
            model="alpie-32b",
            messages=video_messages,
        )


def test_alpie_core_sync_non_streaming_multi_turn():
    client = Pi169Client(api_key="test-key", memory=False)
    reasoning_reply = "<think>Step 1: Product rule.</think>\n\nThe derivative is 3x^2*sin(x) + x^3*cos(x)."

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "id": "cmpl-core-1",
        "model": "alpie-32b",
        "created": 1730000000,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": reasoning_reply},
            }
        ],
        "usage": {"prompt_tokens": 25, "completion_tokens": 22, "total_tokens": 47},
    }

    messages = [
        {"role": "system", "content": "You are a calculus tutor."},
        ChatMessage(role="user", content="Find the derivative of x^3 * sin(x)."),
    ]

    with patch("httpx.Client.post", return_value=mock_response) as mock_post:
        res = client.chat.completions.create(
            model="alpie-32b",
            messages=messages,
            temperature=0.2,
            top_p=0.95,
        )

        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload["model"] == "alpie-32b"
        assert sent_payload["max_tokens"] == 1000
        assert len(sent_payload["messages"]) == 2
        assert res.usage.total_tokens == 47
        assert "<think>" in res.choices[0].message.content


def test_alpie_core_sync_streaming():
    client = Pi169Client(api_key="test-key", memory=False)

    sse_lines = [
        'data: {"id":"cmpl-s1","model":"alpie-32b","created":1730000000,"choices":[{"index":0,"delta":{"content":"Quantum "},"finish_reason":null}]}\n\n',
        'data: {"id":"cmpl-s1","model":"alpie-32b","created":1730000000,"choices":[{"index":0,"delta":{"content":"entanglement"},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]

    mock_stream_response = MagicMock()
    mock_stream_response.status_code = 200
    mock_stream_response.iter_text.return_value = iter(sse_lines)

    mock_stream_cm = MagicMock()
    mock_stream_cm.__enter__.return_value = mock_stream_response
    mock_stream_cm.__exit__.return_value = None

    with patch("httpx.Client.stream", return_value=mock_stream_cm):
        chunks = list(
            client.chat.completions.create(
                model="alpie-32b",
                messages=[{"role": "user", "content": "Define quantum entanglement"}],
                stream=True,
            )
        )

    assert len(chunks) == 2
    assert "".join(c.delta_content for c in chunks) == "Quantum entanglement"


def test_alpie_core_async_non_streaming_and_streaming():
    async def _run():
        async with AsyncPi169Client(api_key="test-key", memory=False) as client:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "id": "cmpl-async-core-1",
                "model": "alpie-32b",
                "created": 1730000000,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Paris"},
                    }
                ],
            }

            with patch.object(client._http_client, "post", return_value=mock_response):
                res = await client.chat.completions.create(
                    model="alpie-32b",
                    messages=[{"role": "user", "content": "Capital of France?"}],
                )
                assert res.choices[0].message.content == "Paris"

            sse_chunks = [
                'data: {"id":"cmpl-as1","model":"alpie-32b","created":1730000000,"choices":[{"index":0,"delta":{"content":"Hello "},"finish_reason":null}]}\n\n',
                'data: {"id":"cmpl-as1","model":"alpie-32b","created":1730000000,"choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}]}\n\n',
                "data: [DONE]\n\n",
            ]

            async def _aiter_text():
                for item in sse_chunks:
                    yield item

            mock_stream_response = MagicMock()
            mock_stream_response.status_code = 200
            mock_stream_response.aiter_text = _aiter_text

            mock_stream_cm = MagicMock()
            mock_stream_cm.__aenter__.return_value = mock_stream_response
            mock_stream_cm.__aexit__.return_value = None

            with patch.object(client._http_client, "stream", return_value=mock_stream_cm):
                stream = await client.chat.completions.create(
                    model="alpie-32b",
                    messages=[{"role": "user", "content": "Say hello"}],
                    stream=True,
                )
                collected = [chunk.delta_content async for chunk in stream]
                assert "".join(collected) == "Hello world"

    asyncio.run(_run())


@pytest.mark.parametrize(
    "status_code,error_payload,expected_exc",
    [
        (401, {"error": {"message": "Invalid key"}}, AuthError),
        (400, {"error": {"message": "Too long", "type": "context_window_exceeded"}}, ContextWindowExceededError),
        (402, {"error": {"message": "Inactive", "type": "key_not_active"}}, KeyNotActive),
        (402, {"error": {"message": "No credits", "type": "limit_exceeded"}}, LimitExceededError),
        (404, {"error": {"message": "Model not found"}}, ModelNotFoundError),
        (429, {"error": {"message": "Rate limit"}}, RateLimitError),
        (503, {"error": {"message": "Overloaded"}}, EngineOverloadedError),
        (500, {"error": {"message": "Internal error"}}, ServerError),
    ],
)
def test_alpie_core_http_error_mapping(status_code, error_payload, expected_exc):
    client = Pi169Client(api_key="test-key", memory=False)

    mock_response = MagicMock()
    mock_response.status_code = status_code
    mock_response.json.return_value = error_payload
    mock_response.text = json.dumps(error_payload)

    with patch("httpx.Client.post", return_value=mock_response):
        with pytest.raises(expected_exc):
            client.chat.completions.create(
                model="alpie-32b",
                messages=[{"role": "user", "content": "Hi"}],
            )


def test_cli_defaults_to_alpie_32b_and_auto_memory(monkeypatch, capsys):
    monkeypatch.setenv("ALPIE_API_KEY", "test-key")
    monkeypatch.setattr(sys, "argv", ["pi169", "Explain 4-bit quantization"])

    fake_response = ChatCompletionResponse(
        id="cmpl-cli-core",
        model="alpie-32b",
        created=1730000000,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="4-bit quantization reduces weights to 4 bits."),
                finish_reason="stop",
            )
        ],
    )

    with patch("pi169.cli.Pi169Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = fake_response
        mock_client_cls.return_value = mock_client

        main()

        init_kwargs = mock_client_cls.call_args.kwargs
        assert init_kwargs["memory"] is True
        assert init_kwargs["session_id"] == "cli-default"

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "alpie-32b"
        assert call_kwargs["messages"] == [{"role": "user", "content": "Explain 4-bit quantization"}]
        mock_client.close.assert_called_once()

    captured = capsys.readouterr()
    assert "4-bit quantization reduces weights to 4 bits." in captured.out