import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from pi169 import Pi169Client, build_multimodal_content


DEFAULT_DEMO_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. Patna or Bengaluru",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_specs",
            "description": "Get parameter count and context window for a 169Pi model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_name": {
                        "type": "string",
                        "description": "Model name, e.g. alpie_seed or alpie-32b",
                    }
                },
                "required": ["model_name"],
            },
        },
    },
]


def _execute_demo_tool(name: str, raw_args: str) -> str:
    """Execute built-in mock tools for CLI tool-calling verification."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        args = {}

    if name == "get_weather":
        city = args.get("city", "Unknown")
        return json.dumps({"city": city, "temperature_c": 26, "condition": "Clear"})

    if name == "get_model_specs":
        model_name = args.get("model_name", "alpie_seed")
        specs = {
            "alpie_seed": {"parameters": "9B", "context_window": 262144, "modalities": ["text", "image", "video"]},
            "alpie-32b": {"parameters": "32B", "context_window": 65536, "modalities": ["text"]},
        }
        return json.dumps(specs.get(model_name, {"model": model_name, "status": "available"}))

    return json.dumps({"status": "executed", "tool": name, "received_args": args})


def main():
    parser = argparse.ArgumentParser(description="Pi169 CLI")
    parser.add_argument("prompt", help="Prompt to send to the model")
    parser.add_argument(
        "--model",
        default="alpie-32b",
        help="Model ID (e.g. alpie-32b, alpie_seed)",
    )
    parser.add_argument("--stream", action="store_true")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate (min 500 for alpie_seed)",
    )

    # Multimodal options (for alpie_seed)
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="Path or URL to an image (repeatable)",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Path to a local video file (for alpie_seed)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Maximum video frames to sample (default: 8)",
    )

    # Tool calling options (for alpie_seed)
    parser.add_argument(
        "--test-tools",
        action="store_true",
        help="Enable built-in demo tools and execute a full tool-call round-trip",
    )
    parser.add_argument(
        "--tools-file",
        default=None,
        help="Path to a JSON file containing OpenAI-compatible tool definitions",
    )

    # Memory options
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Enable persistent local memory",
    )
    parser.add_argument(
        "--session-id",
        default="cli-default",
        help="Memory session ID (default: cli-default)",
    )

    args = parser.parse_args()

    api_key = os.getenv("ALPIE_API_KEY")
    if not api_key:
        raise RuntimeError("ALPIE_API_KEY not set")

    tools = None
    if args.tools_file:
        tools = json.loads(Path(args.tools_file).read_text(encoding="utf-8"))
    elif args.test_tools:
        tools = DEFAULT_DEMO_TOOLS

    client = Pi169Client(api_key=api_key)

    if args.image or args.video:
        content = build_multimodal_content(
            text=args.prompt,
            images=args.image,
            video=args.video,
            max_video_frames=args.max_frames,
        )
    else:
        content = args.prompt

    messages: List[Dict[str, Any]] = [{"role": "user", "content": content}]

    try:
        if tools:
            # Step 1: Send initial request with tool definitions
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                tools=tools,
                memory=args.memory,
                session_id=args.session_id if args.memory else None,
            )
            assistant_msg = response.choices[0].message

            if assistant_msg.tool_calls:
                print(f"[Tool Calls Triggered]: {len(assistant_msg.tool_calls)}")
                messages.append(assistant_msg.to_dict())

                for tc in assistant_msg.tool_calls:
                    print(f"  -> {tc.function.name}({tc.function.arguments})")
                    tool_output = _execute_demo_tool(tc.function.name, tc.function.arguments)
                    print(f"  <- Result: {tool_output}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.function.name,
                            "content": tool_output,
                        }
                    )

                # Step 2: Send tool results back for final answer
                if args.stream:
                    stream = client.chat.completions.create(
                        model=args.model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        tools=tools,
                        stream=True,
                    )
                    for chunk in stream:
                        if chunk.delta_content:
                            print(chunk.delta_content, end="", flush=True)
                    print()
                else:
                    final_response = client.chat.completions.create(
                        model=args.model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        tools=tools,
                    )
                    print(final_response.choices[0].message.content)
            else:
                print(assistant_msg.content)

        elif args.stream:
            stream = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                stream=True,
                memory=args.memory,
                session_id=args.session_id if args.memory else None,
            )

            for chunk in stream:
                if chunk.delta_content:
                    print(chunk.delta_content, end="", flush=True)

            print()

        else:
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                memory=args.memory,
                session_id=args.session_id if args.memory else None,
            )

            print(response.choices[0].message.content)
    finally:
        client.close()


if __name__ == "__main__":
    main()