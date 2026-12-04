"""
Command-line interface for the Pi169 SDK.
"""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict, List

from pi169 import Pi169Client, build_multimodal_content
from pi169.alpie_types import ChatMessage
from pi169.model_registry import MODEL_REGISTRY

DEFAULT_TEST_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather conditions for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g., Patna or Paris"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_specs",
            "description": "Look up specifications for an Alpie model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "Model ID such as alpie-32b or alpie_seed",
                    }
                },
                "required": ["model_id"],
            },
        },
    },
]


def _execute_demo_tool(name: str, raw_arguments: str) -> str:
    """Execute built-in demo tools when --tool-calling is used in the CLI."""
    try:
        args = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError:
        args = {}

    if name == "get_weather":
        city = args.get("city", "Unknown")
        return json.dumps(
            {
                "city": city,
                "temperature_c": 26,
                "condition": "Clear sky",
                "humidity": "45%",
            }
        )

    if name == "get_model_specs":
        model_id = args.get("model_id", "")
        spec = MODEL_REGISTRY.get(model_id)
        if spec:
            return json.dumps(
                {
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "context_window": spec.context_window,
                    "supports_thinking_toggle": spec.supports_thinking_toggle,
                    "supports_images": spec.supports_images,
                    "supports_video": spec.supports_video,
                    "supports_tools": spec.supports_tools,
                }
            )
        return json.dumps({"error": f"Unknown model '{model_id}'"})

    return json.dumps({"status": "executed", "tool": name, "arguments": args})


def _print_message_with_reasoning(message: ChatMessage) -> None:
    """Print thinking trace first (if present), followed by the final answer."""
    if message.reasoning:
        reasoning_text = message.reasoning.strip()
        if not reasoning_text.startswith("<think>"):
            reasoning_text = f"<think>\n{reasoning_text}\n</think>"
        print(reasoning_text)
    if message.content:
        print(message.content)


def _print_stream(stream: Any) -> None:
    """Stream reasoning tokens first, then final content tokens."""
    for chunk in stream:
        if getattr(chunk, "delta_reasoning", ""):
            print(chunk.delta_reasoning, end="", flush=True)
        if chunk.delta_content:
            print(chunk.delta_content, end="", flush=True)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pi169 CLI for Alpie Core & Alpie Seed")
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {version('pi169')}",
    )
    parser.add_argument("prompt", help="Prompt to send to the model")
    parser.add_argument(
        "--model",
        default="alpie-32b",
        help="Model ID to use (default: alpie-32b; use alpie_seed for multimodal/tools)",
    )
    parser.add_argument("--stream", action="store_true", help="Stream output tokens in real time")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum output tokens (500-100000 for alpie_seed; 1-16384 for alpie-32b)",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=None,
        help="Enable step-by-step thinking mode (alpie_seed only; defaults to non-thinking)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_false",
        dest="enable_thinking",
        help="Explicitly disable thinking mode (alpie_seed only)",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Path or URL to an image (can be specified multiple times, alpie_seed only)",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Path to a local video file (extracts frames automatically, alpie_seed only)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Maximum frames to sample when --video is provided (default: 8)",
    )
    parser.add_argument(
        "--tool-calling",
        action="store_true",
        help="Attach built-in demo tools and run a full tool-calling round-trip (alpie_seed only)",
    )
    parser.add_argument(
        "--tools-file",
        default=None,
        help="Path to a JSON file containing a list of OpenAI-compatible tool definitions",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        default=True,
        help="Enable persistent local session memory (enabled by default)",
    )
    parser.add_argument(
        "--no-memory",
        action="store_false",
        dest="memory",
        help="Disable persistent local session memory for this command",
    )
    parser.add_argument(
        "--session-id",
        default="cli-default",
        help="Optional session ID for memory isolation across projects (default: cli-default)",
    )

    args = parser.parse_args()

    api_key = os.getenv("ALPIE_API_KEY")
    if not api_key:
        raise RuntimeError("ALPIE_API_KEY environment variable is not set")

    # Build text or multimodal user content
    if args.image or args.video:
        user_content: Any = build_multimodal_content(
            text=args.prompt,
            images=args.image or None,
            video=args.video,
            max_video_frames=args.max_frames,
        )
    else:
        user_content = args.prompt

    # Load tool definitions if requested
    tools: List[Dict[str, Any]] | None = None
    if args.tools_file:
        tools = json.loads(Path(args.tools_file).read_text(encoding="utf-8"))
    elif args.tool_calling:
        tools = DEFAULT_TEST_TOOLS

    client = Pi169Client(
        api_key=api_key,
        memory=args.memory,
        session_id=args.session_id,
    )
    messages: List[Dict[str, Any]] = [{"role": "user", "content": user_content}]

    try:
        # Tool-calling round-trip mode
        if tools:
            first_response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                tools=tools,
                tool_choice="auto",
                enable_thinking=args.enable_thinking,
                memory=args.memory,
                session_id=args.session_id,
            )

            assistant_msg = first_response.choices[0].message
            if assistant_msg.tool_calls:
                if assistant_msg.reasoning:
                    _print_message_with_reasoning(
                        ChatMessage(role="assistant", reasoning=assistant_msg.reasoning)
                    )
                print(f"[Tool Calls Triggered]: {len(assistant_msg.tool_calls)}")
                messages.append(assistant_msg.to_dict())

                for tc in assistant_msg.tool_calls:
                    print(f"  -> {tc.function.name}({tc.function.arguments})")
                    tool_output = _execute_demo_tool(tc.function.name, tc.function.arguments)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.function.name,
                            "content": tool_output,
                        }
                    )

                if args.stream:
                    stream = client.chat.completions.create(
                        model=args.model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        tools=tools,
                        stream=True,
                        enable_thinking=args.enable_thinking,
                        memory=args.memory,
                        session_id=args.session_id,
                    )
                    _print_stream(stream)
                else:
                    final_response = client.chat.completions.create(
                        model=args.model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        tools=tools,
                        enable_thinking=args.enable_thinking,
                        memory=args.memory,
                        session_id=args.session_id,
                    )
                    _print_message_with_reasoning(final_response.choices[0].message)
            else:
                _print_message_with_reasoning(assistant_msg)
            return

        # Standard or multimodal completion
        if args.stream:
            stream = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                stream=True,
                enable_thinking=args.enable_thinking,
                memory=args.memory,
                session_id=args.session_id,
            )
            _print_stream(stream)
        else:
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                enable_thinking=args.enable_thinking,
                memory=args.memory,
                session_id=args.session_id,
            )
            _print_message_with_reasoning(response.choices[0].message)
    finally:
        client.close()


if __name__ == "__main__":
    main()