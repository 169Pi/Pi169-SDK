import sys
from unittest.mock import MagicMock, patch

from pi169.alpie_types import (
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatMessage,
    FunctionCall,
    ToolCall,
)
from pi169.cli import main


def test_cli_multimodal_image_uses_auto_memory_and_default_non_thinking(tmp_path, monkeypatch, capsys):
    img = tmp_path / "bench.png"
    img.write_bytes(b"fake-png")

    monkeypatch.setenv("ALPIE_API_KEY", "test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pi169",
            "Summarize chart",
            "--model",
            "alpie_seed",
            "--image",
            str(img),
        ],
    )

    fake_response = ChatCompletionResponse(
        id="cmpl-cli-1",
        model="alpie_seed",
        created=1730000000,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Chart summary output"),
                finish_reason="stop",
            )
        ],
    )

    with patch("pi169.cli.Pi169Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = fake_response
        mock_client_cls.return_value = mock_client

        main()

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "alpie_seed"
        assert call_kwargs["enable_thinking"] is None
        assert call_kwargs["memory"] is True
        assert call_kwargs["session_id"] == "cli-default"
        assert isinstance(call_kwargs["messages"][0]["content"], list)
        assert call_kwargs["messages"][0]["content"][0]["text"] == "Summarize chart"
        assert call_kwargs["messages"][0]["content"][1]["type"] == "image_url"
        mock_client.close.assert_called_once()

    captured = capsys.readouterr()
    assert "Chart summary output" in captured.out


def test_cli_enable_and_no_thinking_flags(monkeypatch, capsys):
    monkeypatch.setenv("ALPIE_API_KEY", "test-key")

    fake_response = ChatCompletionResponse(
        id="cmpl-cli-think",
        model="alpie_seed",
        created=1730000000,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Thinking output"),
                finish_reason="stop",
            )
        ],
    )

    with patch("pi169.cli.Pi169Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = fake_response
        mock_client_cls.return_value = mock_client

        # --enable-thinking passes True
        monkeypatch.setattr(
            sys,
            "argv",
            ["pi169", "Reason carefully", "--model", "alpie_seed", "--enable-thinking"],
        )
        main()
        assert mock_client.chat.completions.create.call_args.kwargs["enable_thinking"] is True

        # --no-thinking passes False
        monkeypatch.setattr(
            sys,
            "argv",
            ["pi169", "Fast reply", "--model", "alpie_seed", "--no-thinking"],
        )
        main()
        assert mock_client.chat.completions.create.call_args.kwargs["enable_thinking"] is False

    captured = capsys.readouterr()
    assert "Thinking output" in captured.out


def test_cli_no_memory_flag_disables_memory(monkeypatch, capsys):
    monkeypatch.setenv("ALPIE_API_KEY", "test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pi169",
            "Stateless query",
            "--model",
            "alpie_seed",
            "--no-memory",
        ],
    )

    fake_response = ChatCompletionResponse(
        id="cmpl-cli-nomem",
        model="alpie_seed",
        created=1730000000,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Stateless reply"),
                finish_reason="stop",
            )
        ],
    )

    with patch("pi169.cli.Pi169Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = fake_response
        mock_client_cls.return_value = mock_client

        main()

        assert mock_client_cls.call_args.kwargs["memory"] is False
        assert mock_client.chat.completions.create.call_args.kwargs["memory"] is False

    captured = capsys.readouterr()
    assert "Stateless reply" in captured.out


def test_cli_test_tools_roundtrip(monkeypatch, capsys):
    monkeypatch.setenv("ALPIE_API_KEY", "test-key")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pi169",
            "What is the weather in Patna?",
            "--model",
            "alpie_seed",
            "--tool-calling",
        ],
    )

    first_response = ChatCompletionResponse(
        id="cmpl-tool-1",
        model="alpie_seed",
        created=1730000000,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_patna_1",
                            function=FunctionCall(
                                name="get_weather",
                                arguments='{"city": "Patna"}',
                            ),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
    )

    second_response = ChatCompletionResponse(
        id="cmpl-tool-2",
        model="alpie_seed",
        created=1730000001,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content="It is 26°C and clear in Patna.",
                ),
                finish_reason="stop",
            )
        ],
    )

    with patch("pi169.cli.Pi169Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [first_response, second_response]
        mock_client_cls.return_value = mock_client

        main()

        assert mock_client.chat.completions.create.call_count == 2
        second_call_messages = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
        assert second_call_messages[-1]["role"] == "tool"
        assert second_call_messages[-1]["tool_call_id"] == "call_patna_1"
        assert "Patna" in second_call_messages[-1]["content"]

    captured = capsys.readouterr()
    assert "[Tool Calls Triggered]: 1" in captured.out
    assert "It is 26°C and clear in Patna." in captured.out